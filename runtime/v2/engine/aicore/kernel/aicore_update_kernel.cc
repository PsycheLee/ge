/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aicore_update_kernel.h"
#include "engine/node_converter_utils.h"
#include "register/ffts_node_calculater_registry.h"
#include "engine/aicore/kernel/rt_ffts_plus_launch_args.h"
#include "common/dump/kernel_tracing_utils.h"
#include "exe_graph/runtime/tiling_data.h"
#include "register/kernel_registry_impl.h"
#include "register/op_tiling.h"
#include "common/math/math_util.h"
#include "utils/extern_math_util.h"
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/lowering/shape_utils.h"
#include "engine/ffts_plus/converter/ffts_plus_proto_transfer.h"
namespace gert {
namespace kernel {
namespace {
constexpr uint8_t kHistoryFftsMemIndexGap = 2U;

ge::graphStatus CalcAutoThreadInput(KernelContext *context, const ComputeNodeInfo *compute_node_info,
                                    AICoreThreadParam *argsPara, size_t &count, uint32_t thread_dim) {
  auto indexes = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(CalOffsetKey::INPUT_INDEXES));
  if (indexes == nullptr) {
    KLOGE("Anchor input indexes is nullptr.");
    return ge::GRAPH_FAILED;
  }
  auto indexes_vec = reinterpret_cast<const uint32_t *>(indexes->GetData());
  auto slice_in = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(CalOffsetKey::INPUT_SLICE));
  if (slice_in == nullptr) {
    KLOGE("Anchor input slice nullptr.");
    return ge::GRAPH_FAILED;
  }
  size_t input_num = compute_node_info->GetInputsNum();
  if (input_num != slice_in->GetSize() || input_num >= kMaxOffsetNum) {
    KLOGE("Slice num:%zu or input num:%zu is invalid.", slice_in->GetSize(), input_num);
    return ge::GRAPH_FAILED;
  }
  auto slice_in_vec = reinterpret_cast<const Shape *>(slice_in->GetData());
  const size_t idx_num = indexes->GetSize();
  KLOGD("Cut input index num:%zu, input num:%zu.", idx_num, input_num);
  if (thread_dim == 1) {
    count = input_num;
    KLOGD("Offset is 0 when there is no slice.");
    return ge::GRAPH_SUCCESS;
  }
  for (size_t i = 0U; i < idx_num; ++i) {
    uint32_t index = indexes_vec[i];
    auto tensor = compute_node_info->GetInputTdInfo(index);
    if (tensor == nullptr || index >= slice_in->GetSize()) {
      KLOGE("[Kernel]Input tensor index %u is invalid.", index);
      return ge::GRAPH_FAILED;
    }
    int64_t thread_offset = 1;
    const size_t dim_num = slice_in_vec[index].GetDimNum();
    for (size_t j = 0U; j < dim_num; ++j) {
      if (ge::MulOverflow(thread_offset, slice_in_vec[index][j], thread_offset)) {
        KLOGE("[Kernel] Offset [%ld] calculation error with range: %lu.", thread_offset, slice_in_vec[index][j]);
        return ge::GRAPH_FAILED;
      }
    }
    thread_offset = ge::GetSizeInBytes(thread_offset, tensor->GetDataType());
    if (thread_offset < 0U) {
      KLOGE("[Kernel]Offset[%ld] value is invalid.", thread_offset);
      return ge::GRAPH_FAILED;
    }
    KLOGD("Input anchorIndex: %u, thread_offset: %ld.", index, thread_offset);
    argsPara->offset_vec[index] = static_cast<uint64_t>(thread_offset);
  }
  count = input_num;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CalcAutoThreadOutput(KernelContext *context, const ComputeNodeInfo *compute_node_info,
                                     AICoreThreadParam *argsPara, size_t &count, uint32_t thread_dim) {
  auto indexes = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(CalOffsetKey::OUTPUT_INDEXES));
  if (indexes == nullptr) {
    KLOGE("[Kernel][CalcAutoThreadOutput] Anchor output indexes is nullptr.");
    return ge::GRAPH_FAILED;
  }
  auto indexes_vec = reinterpret_cast<const uint32_t *>(indexes->GetData());
  auto slice_out = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(CalOffsetKey::OUTPUT_SLICE));
  if (slice_out == nullptr) {
    KLOGE("[Kernel][CalcAutoThreadOutput]Anchor output slice nullptr.");
    return ge::GRAPH_FAILED;
  }
  size_t output_num = compute_node_info->GetOutputsNum();
  if (output_num != slice_out->GetSize() || (count + output_num) >= kMaxOffsetNum) {
    KLOGE("[Kernel][CalcAutoThreadOutput] Slice number does not match the output number.");
    return ge::GRAPH_FAILED;
  }
  auto slice_out_vec = reinterpret_cast<const Shape *>(slice_out->GetData());
  const size_t idx_num = indexes->GetSize();
  KLOGD("Cut output index num:%zu, output num:%zu.", idx_num, output_num);
  if (thread_dim == 1) {
    count += output_num;
    KLOGD("Offset is 0 when there is no slice.");
    return ge::GRAPH_SUCCESS;
  }
  for (size_t i = 0U; i < idx_num; ++i) {
    uint32_t index = indexes_vec[i];
    auto tensor = compute_node_info->GetOutputTdInfo(index);
    if (tensor == nullptr || index >= slice_out->GetSize()) {
      KLOGE("[Kernel]Output tensor index %d is invalid.", index);
      return ge::GRAPH_FAILED;
    }
    int64_t thread_offset = 1;
    const size_t dim_num = slice_out_vec[index].GetDimNum();
    for (size_t j = 0U; j < dim_num; ++j) {
      if (ge::MulOverflow(thread_offset, slice_out_vec[index][j], thread_offset)) {
        KLOGE("[Kernel] Offset [%ld] calculation error with range: %lu.", thread_offset, slice_out_vec[index][j]);
        return ge::GRAPH_FAILED;
      }
    }
    thread_offset = ge::GetSizeInBytes(thread_offset, tensor->GetDataType());
    if (thread_offset < 0U) {
      KLOGE("[Kernel]Offset[%ld] value is invalid.", thread_offset);
      return ge::GRAPH_FAILED;
    }
    KLOGD("Output anchorIndex: %u, thread_offset: %ld.", index, thread_offset);
    argsPara->offset_vec[count + index] = static_cast<uint64_t>(thread_offset);
  }
  count += output_num;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus AICoreGetAutoThreadParam(KernelContext *context) {
  auto extend_context = reinterpret_cast<ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  auto auto_thread_param = context->GetOutputPointer<AICoreThreadParam>(static_cast<int32_t>(0U));
  if (auto_thread_param == nullptr || compute_node_info == nullptr) {
    KLOGE("Parameter is nullptr.");
    return ge::GRAPH_FAILED;
  }
  auto slice_num = context->GetInputValue<uint32_t>(static_cast<size_t>(CalOffsetKey::THREAD_DIM));
  if (slice_num == 0U) {
    KLOGE("Thread dim is zero.");
    return ge::GRAPH_FAILED;
  }
  auto_thread_param->blk_dim = context->GetInputValue<uint32_t>(static_cast<size_t>(CalOffsetKey::BLOCK_DIM));
  auto_thread_param->tail_blk_dim = context->GetInputValue<uint32_t>(static_cast<size_t>(CalOffsetKey::TAIL_BLOCK_DIM));
  auto_thread_param->schedule_mode = context->GetInputValue<uint32_t>(static_cast<size_t>(CalOffsetKey::SCHEDULE_MODE));

  size_t count = 0U;
  auto ret = CalcAutoThreadInput(context, compute_node_info, auto_thread_param, count, slice_num);
  if (ret != ge::GRAPH_SUCCESS) {
    KLOGE("Failed to calculate thread input offset.");
    return ge::GRAPH_FAILED;
  }
  auto_thread_param->input_num = count;
  ret = CalcAutoThreadOutput(context, compute_node_info, auto_thread_param, count, slice_num);
  if (ret != ge::GRAPH_SUCCESS) {
    KLOGE("Calculate thread output offset failed.");
    return ge::GRAPH_FAILED;
  }
  auto workspace = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(CalOffsetKey::WORKSPACE));
  if (workspace == nullptr) {
    KLOGE("Workspace pointer is null.");
    return ge::GRAPH_FAILED;
  }
  auto workspace_vec = reinterpret_cast<const size_t *>(workspace->GetData());
  const size_t work_num = workspace->GetSize();
  if (count + work_num >= kMaxOffsetNum) {
    KLOGE("[Kernel][CalcAutoThreadWorkspace] Offset number exceeds maximum size of %zu.", kMaxOffsetNum);
    return ge::GRAPH_FAILED;
  }
  for (size_t j = 0U; j < work_num; ++j) {
    KLOGD("Workspace:%zu, thread_offset: %zu.", j, workspace_vec[j]);
    auto_thread_param->offset_vec[count + j] = static_cast<uint64_t>(workspace_vec[j]);
  }
  auto_thread_param->input_output_num = count;
  GELOGD("Cal param total offset num:%zu with thread dim:%u and schedule mode:%u.", count, slice_num,
         static_cast<uint32_t>(auto_thread_param->schedule_mode));
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CreateThreadParam(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto thread_para = context->GetOutput(0);
  FE_ASSERT_NOTNULL(thread_para);
  thread_para->SetWithDefaultDeleter(new (std::nothrow) AICoreThreadParam());
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus FillAutoThreadProfilingInfo(const KernelContext *context, ProfilingInfoWrapper &prof_info) {
  const auto block_dim = context->GetInputValue<uint32_t>(static_cast<size_t>(CalOffsetKey::BLOCK_DIM));
  prof_info.SetBlockDim(block_dim);
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(AICoreGetAutoThreadParam)
    .RunFunc(AICoreGetAutoThreadParam)
    .OutputsCreator(CreateThreadParam)
    .ProfilingInfoFiller(FillAutoThreadProfilingInfo);

inline void FillDataCtxDmu(rtFftsPlusDataCtx_t *ctx, const DataContextParam &data_para) {
  GELOGD("NonTail length inner: %u, Tail length inner: %u.", data_para.nonTailLengthInner, data_para.tailLengthInner);
  ctx->nonTailLengthInner = data_para.nonTailLengthInner;
  ctx->nonTailNumInner = data_para.nonTailNumInner;
  ctx->nonTailNumOutter = data_para.nonTailNumOutter;
  ctx->nonTailStrideInner = data_para.nonTailStrideInner;
  ctx->nonTailStrideOutter = data_para.nonTailStrideOutter;
  ctx->tailLengthInner = data_para.tailLengthInner;
  ctx->tailNumInner = data_para.tailNumInner;
  ctx->tailNumOutter = data_para.tailNumOutter;
  ctx->tailStrideInner = data_para.tailStrideInner;
  ctx->tailStrideOutter = data_para.tailStrideOutter;
  return;
}
const int64_t kMaxBurstLen = 201326592;
inline ge::graphStatus GenerateDataCtxParam(uint32_t dim0_val, DataContextParam &data_ctx, uint32_t index,
                                            uint32_t ori_stride) {
  uint32_t length_inner = 0U;
  if (ge::MulOverflow(dim0_val, ori_stride, length_inner) || (length_inner > static_cast<uint32_t>(kMaxBurstLen))) {
    GELOGD("Length inner: %u overflow, using burst length.", length_inner);
    length_inner = static_cast<uint32_t>(kMaxBurstLen);
  }
  data_ctx.nonTailLengthInner = length_inner;
  data_ctx.index = index;
  data_ctx.nonTailNumInner = 1;
  data_ctx.nonTailNumOutter = 1;
  data_ctx.nonTailStrideInner = length_inner;
  data_ctx.nonTailStrideOutter = length_inner;
  return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus GenerateTailDataCtxParam(uint32_t dim0_val, DataContextParam &data_ctx, uint32_t ori_stride) {
  uint32_t length_inner = 0U;
  if (ge::MulOverflow(dim0_val, ori_stride, length_inner) || (length_inner > static_cast<uint32_t>(kMaxBurstLen))) {
    GELOGD("Length inner: %u overflow, using burst length.", length_inner);
    length_inner = static_cast<uint32_t>(kMaxBurstLen);
  }
  data_ctx.tailLengthInner = length_inner;
  data_ctx.tailNumOutter = 1;
  data_ctx.tailNumInner = 1;
  data_ctx.tailStrideInner = length_inner;
  data_ctx.tailStrideOutter = length_inner;
  return ge::GRAPH_SUCCESS;
}

/*
 * |                thread0              |               thread1               |              thread2                |
 * |                OP_Ctx_0             |               OP_Ctx_1              |              OP_Ctx_2               |
 * | Data_Ctx_00,Data_Ctx_10,Data_Ctx_20 | Data_Ctx_01,Data_Ctx_11,Data_Ctx_21 |  Data_Ctx_02,Data_Ctx_12,Data_Ctx_22|
 * */
ge::graphStatus UpdateCmoCtxProc(const rtFftsPlusTaskInfo_t *task_info, const ContinuousVector *ctx_ids,
                                 size_t data_num, CmoFlushData &cmo_flush_data, size_t type) {
  FE_ASSERT_NOTNULL(ctx_ids);
  GELOGD("Update data context window_size to [%u], ori window_size is [%u], context num is [%zu]", cmo_flush_data.window_size,
         cmo_flush_data.ori_window_size, ctx_ids->GetSize());
  if (ctx_ids->GetSize() < (cmo_flush_data.ori_window_size * data_num)) {
    GELOGE(ge::FAILED, "Data context num less than windowsize.");
    return ge::GRAPH_FAILED;
  }
  auto ctx_id_vec = reinterpret_cast<const uint32_t *>(ctx_ids->GetData());
  rtFftsPlusComCtx_t *context_head = reinterpret_cast<rtFftsPlusComCtx_t *>(const_cast<void *>(task_info->descBuf));
  uint16_t total_num = task_info->fftsPlusSqe->totalContextNum;
  const auto &addr_base_vv =
      (type == 0) ? cmo_flush_data.flush_data->input_addr_vv : cmo_flush_data.flush_data->output_addr_vv;
  const auto &thread_offset_v =
      (type == 0) ? cmo_flush_data.flush_data->input_offset : cmo_flush_data.flush_data->output_offset;
  uint32_t real_size = cmo_flush_data.real_size;
  if ((real_size >= kFFTSMaxThreadNum) || (real_size > cmo_flush_data.ori_window_size)) {
    GELOGE(ge::FAILED, "[FillDataCtx] Real size(%u) over threads(%zu)/ori_window(%u).", real_size, kFFTSMaxThreadNum,
           cmo_flush_data.ori_window_size);
    return ge::GRAPH_FAILED;
  }
  for (size_t i = 0U; i < data_num; ++i) {
    const auto &data_para = cmo_flush_data.data_params[i];
    if (data_para.index >= kMaxIndexNum) {
      GELOGE(ge::FAILED, "[FillDataCtx]Index(%u) over max size(%zu).", data_para.index, kMaxIndexNum);
      return ge::GRAPH_FAILED;
    }
    for (uint32_t j = 0U; j < real_size; ++j) {
      uint32_t ctx_Id = ctx_id_vec[i * cmo_flush_data.ori_window_size + j];
      GELOGD("Update data context id[%u] with index[%zu] on thread[%u]", ctx_Id, i, j);
      if (ctx_Id >= total_num) {
        GELOGE(ge::FAILED, "Data ctx[%u] over total num[%u].", ctx_Id, total_num);
        return ge::GRAPH_FAILED;
      }
      auto data_ctx = reinterpret_cast<rtFftsPlusDataCtx_t *>(context_head + ctx_Id);
      FillDataCtxDmu(data_ctx, data_para);
      uintptr_t para_base = addr_base_vv[data_para.index][j];
      FE_ASSERT_TRUE(para_base != 0U);
      SetLow32FromSrc(data_ctx->addressBaseL, para_base);
      SetHigh32FromSrc(data_ctx->addressBaseH, para_base);
      // here should set offset when is level 1 memory, with level 2 memory still set 0
      data_ctx->addressOffset = thread_offset_v[data_para.index];
      data_ctx->threadDim = cmo_flush_data.slice_num;
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus GenerateInputCmoParam(KernelContext *context, size_t real_index, uint32_t index,
                                      CmoFlushData &flush_data) {
  if (index >= flush_data.no_tail_size_in || index >= flush_data.tail_size_in) {
    KLOGE("Input index is overflow.");
    return ge::GRAPH_FAILED;
  }
  auto &non_tail_shape = flush_data.no_tail_slice_in[index];
  size_t dim_count = non_tail_shape.GetDimNum();
  GELOGD("Node input index %d has dim num %zu.", index, dim_count);
  if (dim_count == 0U) {
    GELOGE(ge::FAILED, "[GenDataCtxParam]Slice is empty.");
    return ge::GRAPH_FAILED;
  }
  auto input_td = flush_data.compute_node_info->GetInputTdInfo(index);
  if (input_td == nullptr) {
    KLOGE("Input td of index:%u is null.", index);
    return ge::GRAPH_FAILED;
  }
  int64_t stride = 1;
  //  low to high
  for (size_t i = dim_count - 1; i > 0U; --i) {
    if (ge::MulOverflow(stride, non_tail_shape[i], stride)) {
      GELOGD("Stride [%ld] overflow, using burst length.", stride);
      stride = kMaxBurstLen;
    }
  }
  if (stride == 0) {
    KLOGE("Does not support empty tensor as input.");
    return ge::GRAPH_FAILED;
  }
  stride = ge::GetSizeInBytes(stride, input_td->GetDataType());
  GELOGD("DataType: %d, stride: %ld.", input_td->GetDataType(), stride);
  if (stride <= 0 || stride > kMaxBurstLen) {
    stride = kMaxBurstLen;
  }
  uint32_t dim0_val = non_tail_shape[0U];
  if (GenerateDataCtxParam(dim0_val, flush_data.data_params[real_index], index, stride) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  dim0_val = flush_data.tail_slice_in[index][0U];
  return GenerateTailDataCtxParam(dim0_val, flush_data.data_params[real_index], stride);
}

ge::graphStatus GenerateOutputCmoParam(KernelContext *context, size_t real_index, uint32_t index,
                                       CmoFlushData &flush_data) {
  if (index >= flush_data.no_tail_size_out || index >= flush_data.tail_size_out) {
    KLOGE("[GenInputCmoParam] Output index has overflowed.");
    return ge::GRAPH_FAILED;
  }
  auto &non_tail_shape = flush_data.no_tail_slice_out[index];
  size_t dim_count = non_tail_shape.GetDimNum();
  GELOGD("Node output index %u dim count: %zu.", index, dim_count);
  if (dim_count == 0U) {
    GELOGE(ge::FAILED, "[GenDataCtxParam]Slice is empty.");
    return ge::GRAPH_FAILED;
  }
  auto output_td = flush_data.compute_node_info->GetOutputTdInfo(index);
  if (output_td == nullptr) {
    KLOGE("[GenInputCmoParam] Output td of index: %u is null.", index);
    return ge::GRAPH_FAILED;
  }
  int64_t stride = 1;
  //  low to high
  for (size_t i = dim_count - 1; i > 0U; --i) {
    if (ge::MulOverflow(stride, non_tail_shape[i], stride)) {
      GELOGD("Stride [%ld] overflow, using burst length.", stride);
      stride = kMaxBurstLen;
    }
  }
  if (stride == 0) {
    KLOGE("Output of an empty tensor is not supported.");
    return ge::GRAPH_FAILED;
  }
  stride = ge::GetSizeInBytes(stride, output_td->GetDataType());
  GELOGD("DataType: %d, stride: %ld.", output_td->GetDataType(), stride);
  if (stride <= 0 || stride > kMaxBurstLen) {
    stride = kMaxBurstLen;
  }
  uint32_t dim0_val = non_tail_shape[0U];
  if (GenerateDataCtxParam(dim0_val, flush_data.data_params[real_index], index, stride) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  dim0_val = flush_data.tail_slice_out[index].GetDim(0U);
  return GenerateTailDataCtxParam(dim0_val, flush_data.data_params[real_index], stride);
}

inline ge::graphStatus GetCmoFlushDataEx(KernelContext *context, CmoFlushData &cmo_flush_data) {
  auto tail_in = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::LAST_IN_SLICE));
  if (tail_in == nullptr) {
    KLOGE("[GenInputCmoParam] The tail slice of the input is null.");
    return ge::GRAPH_FAILED;
  }
  cmo_flush_data.tail_size_in = tail_in->GetSize();
  cmo_flush_data.tail_slice_in = reinterpret_cast<const Shape *>(tail_in->GetData());

  auto non_tail_out = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::FIRST_OUT_SLICE));
  if (non_tail_out == nullptr) {
    KLOGE("[GenInputCmoParam] Non-tail slice of output is null.");
    return ge::GRAPH_FAILED;
  }
  cmo_flush_data.no_tail_size_out = non_tail_out->GetSize();
  cmo_flush_data.no_tail_slice_out = reinterpret_cast<const Shape *>(non_tail_out->GetData());

  auto tail_out = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::LAST_OUT_SLICE));
  if (tail_out == nullptr) {
    KLOGE("[GenInputCmoParam]Tail slice of output is null.");
    return ge::GRAPH_FAILED;
  }
  cmo_flush_data.tail_size_out = tail_out->GetSize();
  cmo_flush_data.tail_slice_out = reinterpret_cast<const Shape *>(tail_out->GetData());
  return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus GetCmoFlushData(KernelContext *context, const AICoreSubTaskFlush *flush_data,
                                       CmoFlushData &cmo_flush_data) {
  cmo_flush_data.slice_num = flush_data->thread_dim;
  cmo_flush_data.window_size = flush_data->window_size;
  cmo_flush_data.ori_window_size = context->GetInputValue<uint32_t>(static_cast<size_t>(UpdateKey::ORI_WINDOW_SIZE));
  auto param_str = context->MutableInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::DATA_PARAMS));
  if (param_str == nullptr || cmo_flush_data.slice_num == 0U || cmo_flush_data.window_size == 0U) {
    KLOGE("Failed to get input value.");
    return ge::GRAPH_FAILED;
  }
  cmo_flush_data.real_size =
      cmo_flush_data.window_size <= cmo_flush_data.slice_num ? cmo_flush_data.window_size : cmo_flush_data.slice_num;
  cmo_flush_data.data_params = reinterpret_cast<DataContextParam *>(param_str->MutableData());
  auto non_tail_in = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::FIRST_IN_SLICE));
  FE_ASSERT_NOTNULL(non_tail_in);
  cmo_flush_data.no_tail_size_in = non_tail_in->GetSize();
  cmo_flush_data.no_tail_slice_in = reinterpret_cast<const Shape *>(non_tail_in->GetData());
  return GetCmoFlushDataEx(context, cmo_flush_data);
}

ge::graphStatus UpdateCmoInvalidWithFftsMemReuse(const KernelContext *context, const rtFftsPlusTaskInfo_t *task_info,
                                                 const CmoFlushData &cmo_flush_data) {
  auto reuse_ctx_ids = context->GetInputPointer<std::vector<int64_t>>(static_cast<size_t>(UpdateKey::REUSE_CTX));
  if (reuse_ctx_ids == nullptr || reuse_ctx_ids->empty()) {
    GELOGD("There has been no reuse of the ctx id pointer.");
    return ge::GRAPH_SUCCESS;
  }
  auto ctx_ids = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::AICORE_CTX));
  FE_ASSERT_NOTNULL(ctx_ids);
  auto ctx_id_vec = reinterpret_cast<const int32_t*>(ctx_ids->GetData());
  size_t ctx_id_num = ctx_ids->GetSize();
  if (ctx_id_num == 0U) {
    GELOGD("The node doesn't have a ctx id.");
    return ge::GRAPH_SUCCESS;
  }
  auto window_size = cmo_flush_data.window_size;
  if (ctx_id_num < window_size) {
    GELOGE(ge::FAILED, "ctx id num [%zu] isn't less than window size [%u].", ctx_id_num, window_size);
    return ge::GRAPH_FAILED;
  }

  rtFftsPlusComCtx_t *context_head = reinterpret_cast<rtFftsPlusComCtx_t*>(const_cast<void*>(task_info->descBuf));
  uint16_t total_num = task_info->fftsPlusSqe->totalContextNum;
  GELOGD("The window size is [%u].", window_size);
  for (size_t i = 0U; i < reuse_ctx_ids->size(); i = i + window_size) {
    for (size_t j = 0U; j < static_cast<size_t>(window_size); j++) {
      if (i + j >= reuse_ctx_ids->size()) {
        GELOGE(ge::FAILED, "Reuse index [%zu] reuse ctx ids size [%zu].", i + j, reuse_ctx_ids->size());
        return ge::GRAPH_FAILED;
      }
      auto reuse_ctx_id = (*reuse_ctx_ids)[i + j];
      if (reuse_ctx_id >= total_num) {
        GELOGE(ge::FAILED, "Reuse data ctx[%ld] over total num[%u].", reuse_ctx_id, total_num);
        return ge::GRAPH_FAILED;
      }
      auto data_ctx = reinterpret_cast<rtFftsPlusDataCtx_t*>(context_head + reuse_ctx_id);
      FE_ASSERT_NOTNULL(data_ctx);
      auto node_ctx = reinterpret_cast<rtFftsPlusAicAivCtx_t*>(context_head + ctx_id_vec[j]);
      FE_ASSERT_NOTNULL(node_ctx);
      if (data_ctx->successorNum + 1 > RT_CTX_SUCCESSOR_NUM) {
        GELOGI("Data ctx id [%ld] reuse by ctx id [%d] reuse, but data ctx successorlist over 26.",
               reuse_ctx_id, ctx_id_vec[j]);
        continue;
      }
      data_ctx->successorList[data_ctx->successorNum++] = static_cast<uint16_t>(ctx_id_vec[j]);
      node_ctx->predCntInit++;
      node_ctx->predCnt++;
      GELOGD("Add ctx id [%d] to ctx id [%ld] 's successorlist.", ctx_id_vec[j], reuse_ctx_id);
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus UpdateCmoProc(KernelContext *context, const rtFftsPlusTaskInfo_t *task_info,
                              const AICoreSubTaskFlush *flush_data) {
  CmoFlushData cmo_flush_data;
  if (GetCmoFlushData(context, flush_data, cmo_flush_data) != ge::GRAPH_SUCCESS) {
    KLOGE("Get cmo flush data error.");
    return ge::GRAPH_FAILED;
  }
  cmo_flush_data.flush_data = flush_data;
  auto extend_context = reinterpret_cast<ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    KLOGE("Compute node is null.");
    return ge::GRAPH_FAILED;
  }
  cmo_flush_data.compute_node_info = compute_node_info;
  for (size_t i = 0U; i < kMaxCmoType; ++i) {
    auto cmo_idx = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::PREFETCH_IDX) + i);
    FE_ASSERT_NOTNULL(cmo_idx);
    const size_t idx_num = cmo_idx->GetSize();
    if (idx_num == 0U || idx_num >= kMaxIndexNum) {
      continue;
    }
    GELOGD("Update %s's index num %zu.", i == 0U ? "input" : "output", idx_num);
    auto idx_vec = reinterpret_cast<const int32_t *>(cmo_idx->GetData());
    for (size_t index = 0U; index < idx_num; ++index) {
      // one tensor to one data_param
      Status ret;
      if (i > 0U) {
        ret = GenerateOutputCmoParam(context, index, idx_vec[index], cmo_flush_data);
      } else {
        ret = GenerateInputCmoParam(context, index, idx_vec[index], cmo_flush_data);
      }
      if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
      }
    }
    auto ctx_ids = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::PREFETCH_CTX) + i);
    if (UpdateCmoCtxProc(task_info, ctx_ids, idx_num, cmo_flush_data, i) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
  }
  if (UpdateCmoInvalidWithFftsMemReuse(context, task_info, cmo_flush_data) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus AICoreUpdateContext(KernelContext *context) {
  GELOGD("Begin updating AICore node.");
  auto flush_data = context->GetInputPointer<AICoreSubTaskFlush>(static_cast<size_t>(UpdateKey::FLUSH_DATA));
  FE_ASSERT_NOTNULL(flush_data);
  auto task_info = context->GetInputValue<rtFftsPlusTaskInfo_t *>(static_cast<size_t>(UpdateKey::TASK_INFO));
  FE_ASSERT_NOTNULL(task_info);
  FE_ASSERT_NOTNULL(task_info->descBuf);
  FE_ASSERT_NOTNULL(task_info->fftsPlusSqe);
  if (UpdateCmoProc(context, task_info, flush_data) != ge::GRAPH_SUCCESS) {
    KLOGE("Update data context failed.");
    return ge::GRAPH_FAILED;
  }
  auto ctx_ids = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpdateKey::AICORE_CTX));
  FE_ASSERT_NOTNULL(ctx_ids);
  if (flush_data->thread_dim == 0U) {
    KLOGE("Thread dim is zero.");
    return ge::GRAPH_FAILED;
  }
  auto *context_head = reinterpret_cast<rtFftsPlusComCtx_t *>(const_cast<void *>(task_info->descBuf));
  auto ctx_id_vec = reinterpret_cast<const int32_t *>(ctx_ids->GetData());
  const size_t ctx_num = ctx_ids->GetSize();
  uint64_t paraBase = reinterpret_cast<uintptr_t>(flush_data->args_base);
  KLOGD("Update %zu ctx Base:0x%lx, block dim:%d/%d, thread dim:%u.", ctx_num, paraBase, flush_data->blk_dim,
        flush_data->tail_blk_dim, flush_data->thread_dim);
  uint16_t total_num = task_info->fftsPlusSqe->totalContextNum;
  for (size_t idx = 0U; idx < ctx_num; ++idx) {
    if (ctx_id_vec[idx] >= total_num) {
      KLOGE("Context Id(%d) overflow.", ctx_id_vec[idx]);
      return ge::GRAPH_FAILED;
    }
    auto com_ctx = context_head + ctx_id_vec[idx];
    FE_ASSERT_NOTNULL(com_ctx);
    GELOGD("Updated context id [%d], type [%d], schedule mode [%u].", ctx_id_vec[idx], com_ctx->contextType,
           static_cast<uint32_t>(flush_data->schedule_mode));
    if (com_ctx->contextType == RT_CTX_TYPE_AICORE || com_ctx->contextType == RT_CTX_TYPE_AIV) {
      UpdateDyAicAivCtx(reinterpret_cast<rtFftsPlusAicAivCtx_t *>(com_ctx), flush_data, paraBase);
    } else if (com_ctx->contextType == RT_CTX_TYPE_MIX_AIC || com_ctx->contextType == RT_CTX_TYPE_MIX_AIV) {
      UpdateDyMixAicAivCtx(reinterpret_cast<rtFftsPlusMixAicAivCtx_t *>(com_ctx), flush_data, paraBase);
    } else {
      KLOGE("Unsupported context type: %d.", com_ctx->contextType);
      return ge::GRAPH_FAILED;
    }
  }
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(AICoreUpdateContext).RunFunc(AICoreUpdateContext);

ge::graphStatus CheckTilingShapeEqual(KernelContext *context) {
  size_t in_num = context->GetInputNum();
  if (in_num % kSgtSlicePartNum != 0U) {
    KLOGE("Input slice number [%zu] is invalid.", in_num);
    return ge::GRAPH_FAILED;
  }
  bool equal_flag = true;
  for (size_t i = 0U; i < in_num; ++i) {
    const auto slice = context->GetInputPointer<gert::ContinuousVector>(i++);
    FE_ASSERT_NOTNULL(slice);
    const auto slice_tail = context->GetInputPointer<gert::ContinuousVector>(i);
    FE_ASSERT_NOTNULL(slice_tail);
    size_t vec_size = slice->GetSize();
    size_t tail_vec_size = slice_tail->GetSize();
    if (vec_size != tail_vec_size) {
      KLOGE("Slice num[%zu]'s size[%zu] does not match the tail size[%zu].", i, vec_size, tail_vec_size);
      return ge::GRAPH_FAILED;
    }
    const auto shape_vec = reinterpret_cast<const Shape *>(slice->GetData());
    const auto shape_tail_vec = reinterpret_cast<const Shape *>(slice_tail->GetData());
    for (size_t j = 0U; j < vec_size; ++j) {
      if (shape_vec[j] != shape_tail_vec[j]) {
        KLOGD("In slice index[%zu]'s shape index[%zu] is not equal.", i, j);
        equal_flag = false;
        break;
      }
    }
    if (!equal_flag) {
      break;
    }
  }
  auto result = context->GetOutputPointer<uint32_t>(0U);
  FE_ASSERT_NOTNULL(result);
  *result = equal_flag ? 0U : 1U;
  KLOGD("Thread shape equal flag is set to %d.", equal_flag);
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(FFTSCheckTilingShapeEqual).RunFunc(CheckTilingShapeEqual);

ge::graphStatus UpdateFFTSTilingShape(KernelContext *context) {
  auto depend_cv = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpTilingKey::DEPEND_VEC));
  FE_ASSERT_NOTNULL(depend_cv);
  auto slice_cv = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpTilingKey::SLICE_SHAPE));
  FE_ASSERT_NOTNULL(slice_cv);
  auto slice_ori_cv =
      context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(UpTilingKey::SLICE_ORI_SHAPE));
  FE_ASSERT_NOTNULL(slice_ori_cv);
  size_t out_size = slice_cv->GetSize();
  if (out_size != context->GetOutputNum()) {
    KLOGE("Thread size:%zu != context out size:%zu.", out_size, context->GetOutputNum());
    return ge::GRAPH_FAILED;
  }
  // only few op need origin shape when do tiling
  bool need_ori_shape = (out_size == slice_ori_cv->GetSize());
  const auto depend_vec = reinterpret_cast<const size_t *>(depend_cv->GetData());
  KLOGD("Update tiling shape size [%zu], need original shape flag [%d]", out_size, need_ori_shape);
  const auto shape_vec = reinterpret_cast<const Shape *>(slice_cv->GetData());
  const auto shape_ori_vec = reinterpret_cast<const Shape *>(slice_ori_cv->GetData());
  for (size_t index = 0U; index < out_size; ++index) {
    auto out_shape = context->GetOutputPointer<StorageShape>(index);
    if (out_shape == nullptr) {
      KLOGE("[Kernel][FFTSTilingShape] Output shape pointer is null.");
      return ge::GRAPH_FAILED;
    }
    if (depend_vec[index] != 0U) {
      auto in_tensor = context->GetInputPointer<gert::Tensor>(static_cast<size_t>(UpTilingKey::IN_SHAPE_START) + index);
      FE_ASSERT_NOTNULL(in_tensor);
      GELOGD("Copy tensor index: %zu, type: %d.", index, in_tensor->GetDataType());
    }
    out_shape->MutableStorageShape() = shape_vec[index];
    if (need_ori_shape) {
      out_shape->MutableOriginShape() = shape_ori_vec[index];
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus BuildShapesOutputs(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto depend_cv = context->GetInputPointer<gert::ContinuousVector>(0U);
  FE_ASSERT_NOTNULL(depend_cv);
  size_t depend_size = depend_cv->GetSize();
  size_t out_size = context->GetOutputNum();
  GELOGD("Build output shapes size: %zu.", out_size);
  if (depend_size != out_size) {
    KLOGE("[Kernel][BuildShapesOutputs]Size not equal.");
    return ge::GRAPH_FAILED;
  }
  const auto depend_vec = reinterpret_cast<const size_t *>(depend_cv->GetData());
  for (size_t index = 0U; index < out_size; ++index) {
    auto out_shape = context->GetOutput(index);
    FE_ASSERT_NOTNULL(out_shape);
    if (depend_vec[index] != 0U) {
      GELOGD("Index: %zu is data dependent.", index);
    } else {
      out_shape->SetWithDefaultDeleter(new (std::nothrow) StorageShape());
    }
  }
  return ge::GRAPH_SUCCESS;
}

std::vector<std::string> PrintTilingShape(const KernelContext *context) {
  const auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  std::stringstream ss;
  ss << "Update node name[" << extend_context->GetNodeName() << "] tiling shape:";
  std::vector<std::string> msgs;
  msgs.emplace_back(ss.str());
  size_t out_size = context->GetOutputNum();
  ss.str("");
  for (size_t index = 0U; index < out_size; ++index) {
    auto out_shape = context->GetOutputPointer<StorageShape>(index);
    if (out_shape == nullptr) {
      ss << "Out shape ptr is null.";
      break;
    }
    ss << "index:" << index << ", shape:[";
    ss << ShapeToString(out_shape->GetStorageShape()) << "] ";
    ss << "original shape:[";
    ss << ShapeToString(out_shape->GetOriginShape()) << "] ";
  }
  msgs.emplace_back(ss.str());
  return msgs;
}
REGISTER_KERNEL(UpdateFFTSTilingShape)
    .RunFunc(UpdateFFTSTilingShape)
    .OutputsCreator(BuildShapesOutputs)
    .TracePrinter(PrintTilingShape);

ge::graphStatus FFTSCalculateWorkSpace(KernelContext *context) {
  auto thread_dim = context->GetInputValue<uint32_t>(0U);
  auto workspace = context->GetInputPointer<gert::TypedContinuousVector<size_t>>(1U);
  FE_ASSERT_NOTNULL(workspace);
  auto tail_workspace = context->GetInputPointer<gert::TypedContinuousVector<size_t>>(2U);
  FE_ASSERT_NOTNULL(tail_workspace);
  auto out_work = context->GetOutputPointer<gert::TypedContinuousVector<size_t>>(0U);
  FE_ASSERT_NOTNULL(out_work);

  size_t work_size = workspace->GetSize();
  if (work_size != tail_workspace->GetSize()) {
    KLOGE("NoTail(%zu) and tail(%zu) Worksize not equal.", work_size,
          tail_workspace->GetSize());
    return ge::GRAPH_FAILED;
  }
  if (work_size > gert::kDefaultWorkspaceCap) {
    KLOGE("Work size[%zu] overflow.", work_size);
    return ge::GRAPH_FAILED;
  }
  GELOGD("FFTS calculate workspace begin with thread num:%u, work size:%zu.", thread_dim, work_size);
  auto new_work_vec = static_cast<size_t *>(out_work->MutableData());
  const auto old_work_vec = reinterpret_cast<const size_t *>(workspace->GetData());
  const auto old_tail_work_vec = reinterpret_cast<const size_t *>(tail_workspace->GetData());
  for (size_t index = 0U; index < work_size; ++index) {
    new_work_vec[index] = old_work_vec[index] * (thread_dim - 1) + old_tail_work_vec[index];  // 要计算多个tail的最大
    GELOGD("Workspace index:%zu non tail size[%zu], tail size[%zu], all size[%zu].", index, old_work_vec[index],
           old_tail_work_vec[index], new_work_vec[index]);
  }
  out_work->SetSize(work_size);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus BuildWorkspaceOutput(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto out_work = context->GetOutput(0);
  FE_ASSERT_NOTNULL(out_work);
  auto new_vec_holder = gert::ContinuousVector::Create<size_t>(gert::kDefaultWorkspaceCap);
  FE_ASSERT_NOTNULL(new_vec_holder);
  out_work->SetWithDefaultDeleter<uint8_t[]>(new_vec_holder.release());
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(FFTSCalculateWorkSpace).RunFunc(FFTSCalculateWorkSpace).OutputsCreator(BuildWorkspaceOutput);

ge::Status FFTSCalculateFftsMemory(KernelContext *context) {
  auto no_tail_slice = context->GetInputPointer<gert::TypedContinuousVector<size_t>>(0U);
  FE_ASSERT_NOTNULL(no_tail_slice);
  auto tail_slice = context->GetInputPointer<gert::TypedContinuousVector<size_t>>(1U);
  FE_ASSERT_NOTNULL(tail_slice);
  auto out_memory_size = context->GetOutputPointer<gert::TypedContinuousVector<size_t>>(0U);
  FE_ASSERT_NOTNULL(out_memory_size);

  size_t work_size = no_tail_slice->GetSize();
  GELOGD("FFTS calculate work size:%zu.", work_size);
  if ((work_size != tail_slice->GetSize()) || (work_size > gert::kDefaultWorkspaceCap)) {
    KLOGE("NoTail(%zu) or tail(%zu) size is invalid.", work_size, tail_slice->GetSize());
    return ge::GRAPH_FAILED;
  }
  auto new_vec = static_cast<size_t *>(out_memory_size->MutableData());
  const auto old_vec = reinterpret_cast<const size_t *>(no_tail_slice->GetData());
  const auto old_tail_vec = reinterpret_cast<const size_t *>(tail_slice->GetData());
  for (size_t index = 0U; index < work_size; ++index) {
    new_vec[index] = std::max(old_vec[index], old_tail_vec[index]);
    GELOGD("memory index:%zu non tail size[%zu], tail size[%zu], total size[%zu].", index, old_vec[index],
           old_tail_vec[index], new_vec[index]);
  }
  out_memory_size->SetSize(work_size);
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(FFTSCalculateFftsMemory).RunFunc(FFTSCalculateFftsMemory).OutputsCreator(BuildWorkspaceOutput);

ge::Status FFTSCalculateOutputFftsMemory(KernelContext *context) {
  auto no_tail_slice = context->GetInputPointer<gert::TypedContinuousVector<size_t>>(0U);
  FE_ASSERT_NOTNULL(no_tail_slice);
  auto tail_slice = context->GetInputPointer<gert::TypedContinuousVector<size_t>>(1U);
  FE_ASSERT_NOTNULL(tail_slice);
  auto output_index = context->GetInputValue<size_t>(2U);
  auto out_shape = context->GetOutputPointer<Shape>(0U);
  FE_ASSERT_NOTNULL(out_shape);

  size_t out_size = no_tail_slice->GetSize();
  if (out_size != tail_slice->GetSize() || output_index >= out_size) {
    KLOGE("NoTail(%zu) and tail(%zu) size not equal or output index (%zu) is over then slice size.",
          out_size, tail_slice->GetSize(), output_index);
    return ge::GRAPH_FAILED;
  }
  GELOGD("Calculating ffts output size:%zu.", out_size);
  const auto old_vec = reinterpret_cast<const Shape *>(no_tail_slice->GetData());
  const auto old_tail_vec = reinterpret_cast<const Shape *>(tail_slice->GetData());
  if (old_vec[output_index].GetShapeSize() >= old_tail_vec[output_index].GetShapeSize()) {
    *out_shape = old_vec[output_index];
  } else {
    *out_shape = old_tail_vec[output_index];
  }
  GELOGD("memory index:%zu non tail size[%ld], tail size[%ld], real size [%ld].", output_index,
         old_vec[output_index].GetShapeSize(), old_tail_vec[output_index].GetShapeSize(), out_shape->GetShapeSize());

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus BuildOutputFftsMemory(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto out_shapes = context->GetOutput(0);
  FE_ASSERT_NOTNULL(out_shapes);
  out_shapes->SetWithDefaultDeleter(new (std::nothrow) Shape());
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(FFTSCalculateOutputFftsMemory)
    .RunFunc(FFTSCalculateOutputFftsMemory)
    .OutputsCreator(BuildOutputFftsMemory);

void AddCmoInvalidCtxId(KernelContext *context,
                        const size_t index, std::vector<int64_t>* &out_ctx_ids) {
  auto old_invalid_ctx_ids = context->GetInputPointer<ContinuousVector>(index + 1);
  size_t old_invalid_ctx_size = (old_invalid_ctx_ids == nullptr ? 0U : old_invalid_ctx_ids->GetSize());
  if (old_invalid_ctx_size == 0U) {
    return;
  }

  auto old_invalid_ctx_vec = reinterpret_cast<const int64_t *>(old_invalid_ctx_ids->GetData());
  for (size_t i = 0U; i < old_invalid_ctx_size; i++) {
    out_ctx_ids->emplace_back(old_invalid_ctx_vec[i]);
  }
}

ge::Status FFTSCalcFftsMemoryReuseWithHistoryOutput(KernelContext *context,
                                                    const CalcFftsMemoryReuseInfo &calc_ffts_mem_reuse,
                                                    const ContinuousVector *workspace_addrs,
                                                    std::vector<int64_t> *&out_ctx_ids) {
  if (calc_ffts_mem_reuse.old_output_size == 0U) {
    GELOGI("Historical output ffts memory addr is zero.");
    return ge::GRAPH_SUCCESS;
  }
  auto worspace_addrs_vec = reinterpret_cast<memory::FftsMemBlock *const *>(workspace_addrs->GetData());
  auto old_real_index =  // from end to begin
      calc_ffts_mem_reuse.old_output_index + calc_ffts_mem_reuse.old_output_size - kHistoryFftsMemIndexGap;
  for (size_t index = 0U; index < calc_ffts_mem_reuse.old_output_size; index += kHistoryFftsMemIndexGap) {
    auto old_output_addr = context->GetInputValue<memory::FftsMemBlock *>(old_real_index - index);
    for (size_t i = 0U; i < calc_ffts_mem_reuse.workspace_addrs_size; i++) {
      if (worspace_addrs_vec[i]->Addr(0U) != old_output_addr->Addr(0U)) {
        continue;
      }
      AddCmoInvalidCtxId(context, old_real_index - index, out_ctx_ids);
    }

    auto output_addrs_index = calc_ffts_mem_reuse.output_addrs_index;
    for (size_t i = 0U; i < calc_ffts_mem_reuse.output_addrs_size; i++) {
      auto output_addr = context->GetInputValue<memory::FftsMemBlock *>(output_addrs_index++);
      if (output_addr->Addr(0U) != old_output_addr->Addr(0U)) {
        continue;
      }
      AddCmoInvalidCtxId(context, old_real_index - index, out_ctx_ids);
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::Status FFTSCalculateFftsMemoryReuse(KernelContext *context) {
  auto out_ctxs = context->GetOutputPointer<std::vector<int64_t>>(0U);
  FE_ASSERT_NOTNULL(out_ctxs);
  out_ctxs->clear();
  size_t input_index = 0U;
  CalcFftsMemoryReuseInfo calc_ffts_mem_reuse;
  auto workspace_addrs = context->GetInputPointer<ContinuousVector>(input_index++);
  FE_ASSERT_NOTNULL(workspace_addrs);
  calc_ffts_mem_reuse.output_addrs_size = context->GetInputValue<size_t>(input_index++);
  calc_ffts_mem_reuse.output_addrs_index = input_index;

  input_index += calc_ffts_mem_reuse.output_addrs_size;
  calc_ffts_mem_reuse.old_output_size = context->GetInputValue<size_t>(input_index++);
  calc_ffts_mem_reuse.old_output_index = input_index;

  calc_ffts_mem_reuse.workspace_addrs_size = workspace_addrs->GetSize();
  GELOGD("Reuse info: output_addrs_size=%zu, output_addrs_index=%zu, old_output_size=%zu, old_output_index=%zu",
         calc_ffts_mem_reuse.output_addrs_size, calc_ffts_mem_reuse.output_addrs_index,
         calc_ffts_mem_reuse.old_output_size, calc_ffts_mem_reuse.old_output_index);
  FFTSCalcFftsMemoryReuseWithHistoryOutput(context, calc_ffts_mem_reuse, workspace_addrs, out_ctxs);

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus BuildFFTSCalculateFftsMemoryReuse(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto out_ctxs = context->GetOutput(0);
  FE_ASSERT_NOTNULL(out_ctxs);
  out_ctxs->SetWithDefaultDeleter(new (std::nothrow) std::vector<int64_t>);
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(FFTSCalculateFftsMemoryReuse)
    .RunFunc(FFTSCalculateFftsMemoryReuse)
    .OutputsCreator(BuildFFTSCalculateFftsMemoryReuse);

void InitCtxModeAddr(size_t index, const AICoreSubTaskFlush *flush_data, uintptr_t *args_host_data) {
  uint64_t mode_addr = 0U;
  uint32_t len = 0U;
  (void)rtGetC2cCtrlAddr(&mode_addr, &len);
  for (uint32_t i = 0U; i < flush_data->thread_dim; ++i) {
    const size_t ctx_io_idx = (flush_data->param_ptr_offset * i) + index;
    GELOGD("Mode addr:0x%lx, addr index: %zu, thread index: %u, args index: %zu", mode_addr, index, i, ctx_io_idx);
    args_host_data[ctx_io_idx] = mode_addr;
  }
}

ge::graphStatus GetFlushDataVal(const KernelContext *context, AICoreSubTaskFlush *flush_data,
                                const AICoreThreadParam *thread_para) {
  auto thread_dim = context->GetInputValue<uint32_t>(static_cast<size_t>(ArgsInKey::THREAD_DIM));
  auto window_size = context->GetInputValue<uint32_t>(static_cast<size_t>(ArgsInKey::WINDOW_SIZE));
  auto sink_ret = context->GetInputPointer<AICoreSinkRet>(static_cast<size_t>(ArgsInKey::SINK_RET));
  FE_ASSERT_NOTNULL(sink_ret);
  auto need_mode_addr = context->GetInputValue<uint32_t>(static_cast<size_t>(ArgsInKey::NEED_MODE_ADDR));
  if (thread_dim > kFFTSMaxThreadNum) {
    GELOGE(ge::FAILED, "[GetFlushDataVal]Thread dim[%u] is invalid.", thread_dim);
    return ge::GRAPH_FAILED;
  }
  flush_data->need_mode_addr = (need_mode_addr == 1U);
  flush_data->thread_dim = thread_dim;
  flush_data->window_size = window_size;
  flush_data->aic_non_tail_task_start_pc = sink_ret->aic_non_tail_task_start_pc;
  flush_data->aic_tail_task_start_pc = sink_ret->aic_tail_task_start_pc;
  flush_data->aic_icache_prefetch_cnt = sink_ret->aic_icache_prefetch_cnt;
  flush_data->aiv_non_tail_task_start_pc = sink_ret->aiv_non_tail_task_start_pc;
  flush_data->aiv_tail_task_start_pc = sink_ret->aiv_tail_task_start_pc;
  flush_data->aiv_icache_prefetch_cnt = sink_ret->aiv_icache_prefetch_cnt;
  flush_data->blk_dim = thread_para->blk_dim;
  flush_data->tail_blk_dim = thread_para->tail_blk_dim;
  flush_data->schedule_mode = thread_para->schedule_mode;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus FFTSUpdateAICoreArgs(KernelContext *context) {
  auto check_res = context->GetInputValue<uint32_t>(static_cast<size_t>(ArgsInKey::CHECK_RES));
  auto workspace = context->GetInputPointer<ContinuousVector>(static_cast<size_t>(ArgsInKey::WORKSPACE));
  FE_ASSERT_NOTNULL(workspace);
  auto thread_para = context->GetInputPointer<AICoreThreadParam>(static_cast<size_t>(ArgsInKey::THREAD_PARAM));
  FE_ASSERT_NOTNULL(thread_para);
  auto in_mem_type = context->GetInputPointer<ContinuousVector>(static_cast<size_t>(ArgsInKey::IN_MEM_TYPE));
  FE_ASSERT_NOTNULL(in_mem_type);
  auto out_mem_type = context->GetInputPointer<ContinuousVector>(static_cast<size_t>(ArgsInKey::OUT_MEM_TYPE));
  FE_ASSERT_NOTNULL(out_mem_type);
  auto args_para = context->GetInputValue<NodeMemPara *>(static_cast<size_t>(ArgsInKey::ARGS_PARA));
  FE_ASSERT_NOTNULL(args_para);
  FE_ASSERT_NOTNULL(args_para->host_addr);
  FE_ASSERT_NOTNULL(args_para->dev_addr);
  auto flush_data = context->GetOutputPointer<AICoreSubTaskFlush>(static_cast<size_t>(ArgsOutKey::FLUSH_DATA));
  FE_ASSERT_NOTNULL(flush_data);
  if (GetFlushDataVal(context, flush_data, thread_para) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  size_t input_num = thread_para->input_num;
  size_t output_num = thread_para->input_output_num - thread_para->input_num;
  if (input_num > kMaxIndexNum || output_num > kMaxIndexNum) {
    KLOGE("In/Out io num: %zu/%zu exceeds max num.", input_num, output_num);
    return ge::GRAPH_FAILED;
  }
  if ((in_mem_type->GetSize() != input_num) || (out_mem_type->GetSize() != output_num)) {
    KLOGE("In/Out mem type size: %zu/%zu is invalid.", in_mem_type->GetSize(), out_mem_type->GetSize());
    return ge::GRAPH_FAILED;
  }
  auto in_mem_type_vec = reinterpret_cast<const uint32_t *>(in_mem_type->GetData());
  auto out_mem_type_vec = reinterpret_cast<const uint32_t *>(out_mem_type->GetData());
  size_t work_size = workspace->GetSize();
  size_t add_addr_size = flush_data->need_mode_addr ? 1U : 0U;
  flush_data->param_ptr_offset = add_addr_size + thread_para->input_output_num + work_size + 1;
  KLOGD("Update mode addr: %zu, args io: %u, workspace: %zu, check_res: %u.", add_addr_size, thread_para->input_output_num,
        work_size, check_res);
  auto rt_args = reinterpret_cast<RtFFTSKernelLaunchArgs *>(args_para->host_addr);
  uintptr_t *args_base_addr = static_cast<uintptr_t *>(rt_args->GetArgBase());
  FE_ASSERT_NOTNULL(args_base_addr);
  size_t tiling_offset = (check_res != 0U) ? rt_args->GetTilingOffset() : 0U;
  size_t args_pos = rt_args->GetArgsPos();
  uintptr_t *args_host_data = &args_base_addr[args_pos];
  size_t real_size = flush_data->param_ptr_offset * flush_data->thread_dim * sizeof(uintptr_t);
  if (real_size > rt_args->GetArgsCap(RtFFTSKernelLaunchArgs::kArgsHostAddr)) {
    KLOGE("Args size [%zu] exceeds capacity [%zu].", real_size, rt_args->GetArgsCap(RtFFTSKernelLaunchArgs::kArgsHostAddr));
    return ge::GRAPH_FAILED;
  }
  size_t args_abs_pos = rt_args->GetArgsAbsPos();
  flush_data->args_base = static_cast<void *>(&(static_cast<uint8_t *>(args_para->dev_addr)[args_abs_pos]));
  GELOGD("Args: host_pos[%zu], absolute_pos[%zu], rt_args_base[%lx], dev_args_addr[%lx].", args_pos, args_abs_pos,
         args_para->host_addr, flush_data->args_base);
  size_t io_index = 0U;
  // mode addr
  if (flush_data->need_mode_addr) {
    InitCtxModeAddr(io_index++, flush_data, args_host_data);
  }
  // input + output
  for (size_t input_i = 0U; input_i < thread_para->input_output_num; ++input_i) {
    uint32_t mem_pool_type = input_i < thread_para->input_num ? in_mem_type_vec[input_i]
                                                              : out_mem_type_vec[input_i - thread_para->input_num];
    if (mem_pool_type == 0U) {
      auto tensor_data =
          context->GetInputValue<gert::GertTensorData *>(static_cast<size_t>(ArgsInKey::IO_START) + input_i);
      FE_ASSERT_NOTNULL(tensor_data);
      FE_ASSERT_TRUE(InitCtxIoAddrs(io_index, tensor_data, thread_para, flush_data, args_host_data));
    } else {
      auto ffts_mem =
          context->GetInputValue<memory::FftsMemBlock *>(static_cast<size_t>(ArgsInKey::IO_START) + input_i);
      FE_ASSERT_NOTNULL(ffts_mem);
      FE_ASSERT_TRUE(InitCtxIoAddrs(io_index, ffts_mem, thread_para, flush_data, args_host_data));
    }
    io_index++;
  }
  // workspace
  auto addrs_data = reinterpret_cast<memory::FftsMemBlock *const *>(workspace->GetData());
  for (size_t i = 0U; i < work_size; ++i) {
    FE_ASSERT_NOTNULL(addrs_data[i]);
    FE_ASSERT_TRUE(InitCtxIoAddrs(io_index, addrs_data[i], thread_para, flush_data, args_host_data));
    io_index++;
  }
  // (tail)tiling data address
  size_t tiling_pos = rt_args->GetTilingAbsPos();
  auto tiling_base = static_cast<void *>(&(static_cast<uint8_t *>(args_para->dev_addr)[tiling_pos]));
  InitOpTiling(io_index, flush_data, args_host_data, tiling_offset, tiling_base);
  KLOGD("Args host real size [%zu] with max size [%zu].", real_size, args_para->size);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CalcShapesSize(size_t index, bool is_input, const ComputeNodeInfo *compute_node_info,
                               const Shape *slice_vec, std::vector<uint64_t> &shapes_size_vec) {
  auto tensor = is_input ? compute_node_info->GetInputTdInfo(index) : compute_node_info->GetOutputTdInfo(index);
  if (tensor == nullptr) {
    GELOGE(ge::FAILED, "[Kernel]Tensor is null.");
    return ge::GRAPH_FAILED;
  }
  int64_t shapes_size = 1;
  const size_t dim_num = slice_vec[index].GetDimNum();
  for (size_t j = 0U; j < dim_num; ++j) {
    if (ge::MulOverflow(shapes_size, slice_vec[index][j], shapes_size)) {
      GELOGE(ge::FAILED, "[Kernel]Offset[%ld] calculate err with range:%ld.", shapes_size, slice_vec[index][j]);
      return ge::GRAPH_FAILED;
    }
  }
  shapes_size = ge::GetSizeInBytes(shapes_size, tensor->GetDataType());
  if (shapes_size < 0U) {
    GELOGE(ge::FAILED, "[Kernel]Offset[%ld] value is invalid.", shapes_size);
    return ge::GRAPH_FAILED;
  }
  GELOGD("Output anchorIndex: %u, thread_offset: %ld.", index, shapes_size);
  shapes_size_vec.emplace_back(static_cast<uint64_t>(shapes_size));
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CalcAICoreThreadShapesSize(const KernelContext *context, bool is_input, size_t idx_num,
                                           std::vector<uint64_t> &non_tail_shapes_size_vec,
                                           std::vector<uint64_t> &tail_shapes_size_vec) {
  auto slice = is_input
                   ? context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(DataDumpKey::IN_SHAPES))
                   : context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(DataDumpKey::OUT_SHAPES));
  auto last_slice =
      is_input ? context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(DataDumpKey::LAST_IN_SHAPES))
               : context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(DataDumpKey::LAST_OUT_SHAPES));
  if (slice == nullptr || last_slice == nullptr) {
    GELOGE(ge::FAILED, "[Kernel][CalcAICoreThreadOffset]Anchor %s slice nullptr or last slice nullptr.",
           is_input ? "input" : "output");
    return ge::GRAPH_FAILED;
  }
  if (slice->GetSize() != idx_num || last_slice->GetSize() != idx_num) {
    GELOGE(ge::FAILED,
           "[Kernel][CalcAICoreThreadOffset]Anchor %s slice size(%zu) or last slice size(%zu) is not idx_num(%zu).",
           is_input ? "input" : "output", slice->GetSize(), last_slice->GetSize(), idx_num);
    return ge::GRAPH_FAILED;
  }

  auto slice_vec = reinterpret_cast<const Shape *>(slice->GetData());
  auto last_slice_vec = reinterpret_cast<const Shape *>(last_slice->GetData());
  // non-tail and tail
  auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  FE_ASSERT_NOTNULL(compute_node_info);
  for (size_t i = 0U; i < idx_num; ++i) {
    if (CalcShapesSize(i, is_input, compute_node_info, slice_vec, non_tail_shapes_size_vec) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
    if (CalcShapesSize(i, is_input, compute_node_info, last_slice_vec, tail_shapes_size_vec) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
  }

  return ge::GRAPH_SUCCESS;
}

inline uint64_t GetAddrSize(size_t index, bool is_input, uint32_t thread_id, uint32_t thread_dim,
                            const std::vector<uint64_t> &input_non_tail_shapes_size_vec,
                            const std::vector<uint64_t> &input_tail_shapes_size_vec,
                            const std::vector<uint64_t> &output_non_tail_shapes_size_vec,
                            const std::vector<uint64_t> &output_tail_shapes_size_vec) {
  if (is_input) {
    if (thread_id == thread_dim - 1) {
      return input_tail_shapes_size_vec[index];
    } else {
      return input_non_tail_shapes_size_vec[index];
    }
  } else {
    if (thread_id == thread_dim - 1) {
      return output_tail_shapes_size_vec[index];
    } else {
      return output_non_tail_shapes_size_vec[index];
    }
  }
}

inline ge::graphStatus GetAddrByMempoolType(uint32_t mem_pool_type, size_t input_i, bool is_input, size_t index,
                                            uint32_t thread_id, const KernelContext *context, uint64_t &addr,
                                            const std::vector<uint64_t> &input_non_tail_shapes_size_vec,
                                            const std::vector<uint64_t> &output_non_tail_shapes_size_vec,
                                            const std::vector<uint32_t> &input_slice_indexes_vec,
                                            const std::vector<uint32_t> &output_slice_indexes_vec) {
  if (mem_pool_type == 0U) {  // one layer pool
    auto tensor_data =
        context->GetInputValue<gert::GertTensorData *>(static_cast<size_t>(DataDumpKey::IO_START) + input_i);
    FE_ASSERT_NOTNULL(tensor_data);
    FE_ASSERT_NOTNULL(tensor_data->GetAddr());
    const uintptr_t data_base = static_cast<uintptr_t>(ge::PtrToValue(tensor_data->GetAddr()));
    uint64_t offset = 0;
    if (is_input) {
      // if slice: offset is input_non_tail_shapes_size_vec[index]; if not slice: offset is 0
      if (std::count(input_slice_indexes_vec.begin(), input_slice_indexes_vec.end(), index) != 0) {
        offset = input_non_tail_shapes_size_vec[index];
      } else {
        offset = 0;
      }
    } else {
      if (std::count(output_slice_indexes_vec.begin(), output_slice_indexes_vec.end(), index) != 0) {
        offset = output_non_tail_shapes_size_vec[index];
      } else {
        offset = 0;
      }
    }
    addr = static_cast<uint64_t>(data_base + thread_id * offset);
  } else {  // two layer pool
    auto ffts_mem =
        context->GetInputValue<memory::FftsMemBlock *>(static_cast<size_t>(DataDumpKey::IO_START) + input_i);
    FE_ASSERT_NOTNULL(ffts_mem);
    addr = static_cast<uint64_t>(ge::PtrToValue(ffts_mem->Addr(thread_id)));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetInputOutputSliceIndexes(const KernelContext *context, std::vector<uint32_t> &input_slice_indexes_vec,
                                           std::vector<uint32_t> &output_slice_indexes_vec) {
  auto input_slice_indexes =
      context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(DataDumpKey::INPUT_SLICE_INDEXES));
  FE_ASSERT_NOTNULL(input_slice_indexes);
  auto in_slice_indexes_vec = reinterpret_cast<const uint32_t *>(input_slice_indexes->GetData());
  const size_t input_slice_indexes_num = input_slice_indexes->GetSize();
  for (size_t i = 0; i < input_slice_indexes_num; ++i) {
    input_slice_indexes_vec.emplace_back(in_slice_indexes_vec[i]);
  }
  auto output_slice_indexes =
      context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(DataDumpKey::OUTPUT_SLICE_INDEXES));
  FE_ASSERT_NOTNULL(output_slice_indexes);
  auto out_slice_indexes_vec = reinterpret_cast<const uint32_t *>(output_slice_indexes->GetData());
  const size_t output_slice_indexes_num = output_slice_indexes->GetSize();
  for (size_t i = 0; i < output_slice_indexes_num; ++i) {
    output_slice_indexes_vec.emplace_back(out_slice_indexes_vec[i]);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus AICoreUpdateGeDataDumpInfo(const KernelContext *context, gert::DataDumpInfoWrapper &wrapper) {
  uint32_t thread_dim = context->GetInputValue<uint32_t>(static_cast<size_t>(DataDumpKey::THREAD_DIM));
  if (thread_dim == 0U) {
    GELOGE(ge::FAILED, "Thread dim is zero.");
    return ge::GRAPH_FAILED;
  }
  auto thread_para = context->GetInputPointer<AICoreThreadParam>(static_cast<size_t>(DataDumpKey::THREAD_PARAM));
  FE_ASSERT_NOTNULL(thread_para);
  auto in_mem_type = context->GetInputPointer<ContinuousVector>(static_cast<size_t>(DataDumpKey::IN_MEM_TYPE));
  FE_ASSERT_NOTNULL(in_mem_type);
  auto out_mem_type = context->GetInputPointer<ContinuousVector>(static_cast<size_t>(DataDumpKey::OUT_MEM_TYPE));
  FE_ASSERT_NOTNULL(out_mem_type);

  size_t input_num = thread_para->input_num;
  size_t output_num = thread_para->input_output_num - thread_para->input_num;
  if (input_num > kMaxIndexNum || output_num > kMaxIndexNum) {
    GELOGE(ge::FAILED, "In/Out io num:%zu/%zu over max num.", input_num, output_num);
    return ge::GRAPH_FAILED;
  }
  if ((in_mem_type->GetSize() != input_num) || (out_mem_type->GetSize() != output_num)) {
    GELOGE(ge::FAILED, "In/Out mem type size:%zu/%zu is invalid.", in_mem_type->GetSize(), out_mem_type->GetSize());
    return ge::GRAPH_FAILED;
  }
  auto in_mem_type_vec = reinterpret_cast<const uint32_t *>(in_mem_type->GetData());
  auto out_mem_type_vec = reinterpret_cast<const uint32_t *>(out_mem_type->GetData());

  auto ctx_ids = context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(DataDumpKey::AICORE_CTX));
  FE_ASSERT_NOTNULL(ctx_ids);
  auto ctx_id_vec = reinterpret_cast<const int32_t *>(ctx_ids->GetData());

  std::vector<uint64_t> input_non_tail_shapes_size_vec;
  std::vector<uint64_t> input_tail_shapes_size_vec;
  if (CalcAICoreThreadShapesSize(context, true, input_num, input_non_tail_shapes_size_vec,
                                 input_tail_shapes_size_vec) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  std::vector<uint64_t> output_non_tail_shapes_size_vec;
  std::vector<uint64_t> output_tail_shapes_size_vec;
  if (CalcAICoreThreadShapesSize(context, false, output_num, output_non_tail_shapes_size_vec,
                                 output_tail_shapes_size_vec) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  uint32_t window_size = static_cast<uint32_t>(ctx_ids->GetSize());
  if (window_size == 0) {
    GELOGE(ge::FAILED, "Ctx_id_vec is empty.");
    return ge::GRAPH_FAILED;
  }
  std::vector<uint32_t> input_slice_indexes_vec;
  std::vector<uint32_t> output_slice_indexes_vec;
  if (GetInputOutputSliceIndexes(context, input_slice_indexes_vec, output_slice_indexes_vec) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  for (uint32_t thread_id = 0; thread_id < thread_dim; ++thread_id) {
    uint32_t ctxid = ctx_id_vec[thread_id % window_size];
    if (wrapper.CreateFftsCtxInfo(thread_id, ctxid) != ge::GRAPH_SUCCESS) {
      GELOGE(ge::FAILED, "CreateFftsCtxInfo failed, thread_id:%u, ctxid:%u.", thread_id, ctxid);
      return ge::GRAPH_FAILED;
    }
    // input + output
    for (size_t input_i = 0U; input_i < thread_para->input_output_num; ++input_i) {
      bool is_input = input_i < input_num;
      size_t index = is_input ? input_i : (input_i - input_num);
      uint32_t mem_pool_type = is_input ? in_mem_type_vec[index] : out_mem_type_vec[index];
      uint64_t addr_size =
          GetAddrSize(index, is_input, thread_id, thread_dim, input_non_tail_shapes_size_vec,
                      input_tail_shapes_size_vec, output_non_tail_shapes_size_vec, output_tail_shapes_size_vec);
      uint64_t addr = 0;
      if (GetAddrByMempoolType(mem_pool_type, input_i, is_input, index, thread_id, context, addr,
                               input_non_tail_shapes_size_vec, output_non_tail_shapes_size_vec, input_slice_indexes_vec,
                               output_slice_indexes_vec) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
      }
      if (wrapper.AddFftsCtxAddr(thread_id, is_input, addr, addr_size) != ge::GRAPH_SUCCESS) {
        GELOGE(ge::FAILED, "AddFftsCtxAddr input failed, thread_id:%u, ctxid:%u, input_addr:%lu, input_size:%lu.",
               thread_id, ctxid, addr, addr_size);
        return ge::GRAPH_FAILED;
      }
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus AICoreUpdateDataDumpInfo(KernelContext *context) {
  (void)context;
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(AICoreUpdateDataDumpInfo)
    .RunFunc(AICoreUpdateDataDumpInfo)
    .DataDumpInfoFiller(AICoreUpdateGeDataDumpInfo);

ge::graphStatus AICoreUpdateGeExceptionDumpInfo(const KernelContext *context, gert::ExceptionDumpInfoWrapper &wrapper) {
  uint32_t thread_dim = context->GetInputValue<uint32_t>(static_cast<size_t>(ExceptionDumpKey::THREAD_DIM));
  if (thread_dim == 0U) {
    GELOGE(ge::FAILED, "Thread dim is zero.");
    return ge::GRAPH_FAILED;
  }
  auto workspace = context->GetInputPointer<ContinuousVector>(static_cast<size_t>(ExceptionDumpKey::WORKSPACE));
  FE_ASSERT_NOTNULL(workspace);
  // workspace
  size_t work_size = workspace->GetSize();
  auto addrs_data = reinterpret_cast<memory::FftsMemBlock *const *>(workspace->GetData());
  for (size_t i = 0U; i < work_size; ++i) {
    FE_ASSERT_NOTNULL(addrs_data[i]);
    for (uint32_t thread_id = 0; thread_id < thread_dim; ++thread_id) {
      uintptr_t workspace_addr = static_cast<uintptr_t>(ge::PtrToValue(addrs_data[i]->Addr(thread_id)));
      int64_t addr_size = static_cast<int64_t>(addrs_data[i]->GetSize());
      GELOGD("Add workspace, index:%zu, thread_id:%u, workspace_addr:%lu, addr_size:%ld, work_size:%zu.", i, thread_id,
             static_cast<uint64_t>(workspace_addr), addr_size, work_size);
      wrapper.AddWorkspace(workspace_addr, addr_size);
    }
  }

  // args
  auto args_para = context->GetInputValue<NodeMemPara *>(static_cast<size_t>(ExceptionDumpKey::ARGS_PARA));
  FE_ASSERT_NOTNULL(args_para);
  FE_ASSERT_NOTNULL(args_para->host_addr);
  auto rt_args = reinterpret_cast<RtFFTSKernelLaunchArgs *>(args_para->host_addr);
  uintptr_t args_addr =
      static_cast<uintptr_t>(ge::PtrToValue(rt_args->GetArgsPointer<uint8_t>(RtFFTSKernelLaunchArgs::kArgsHostAddr)));
  size_t args_size = rt_args->GetArgsCap(RtFFTSKernelLaunchArgs::kArgsHostAddr);
  GELOGD("Added host arguments, args_addr: %lu, args_size: %zu.", static_cast<uint64_t>(args_addr), args_size);
  wrapper.SetHostArgs(args_addr, args_size);

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus AICoreUpdateExceptionDumpInfo(KernelContext *context) {
  (void)context;
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(AICoreUpdateExceptionDumpInfo)
    .RunFunc(AICoreUpdateExceptionDumpInfo)
    .ExceptionDumpInfoFiller(AICoreUpdateGeExceptionDumpInfo);

ge::graphStatus CreateFlushData(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto flush_data = context->GetOutput(static_cast<size_t>(ArgsOutKey::FLUSH_DATA));
  FE_ASSERT_NOTNULL(flush_data);
  flush_data->SetWithDefaultDeleter(new (std::nothrow) AICoreSubTaskFlush());
  return ge::GRAPH_SUCCESS;
}

void PrintArgs(const KernelContext *context, std::vector<std::string> &args_str) {
  auto args_para = context->GetInputValue<NodeMemPara *>(static_cast<size_t>(ArgsInKey::ARGS_PARA));
  if (args_para == nullptr) {
    args_str.emplace_back("Launch args pointer is null.");
    return;
  }
  auto rt_args = reinterpret_cast<RtFFTSKernelLaunchArgs *>(args_para->host_addr);
  uintptr_t *args_base_addr = static_cast<uintptr_t *>(rt_args->GetArgBase());
  std::stringstream ss;
  ss << "Tiling data: ";
  size_t print_size = (rt_args->GetArgsAbsPos() - rt_args->GetTilingAbsPos()) / sizeof(TensorAddress);
  PrintHex(args_base_addr, print_size, ss);
  args_str.emplace_back(ss.str());
  ss.str("");
  ss << "All args: ";
  print_size = rt_args->GetArgsCap(RtFFTSKernelLaunchArgs::kArgsHostAddr) / sizeof(TensorAddress);
  PrintHex(args_base_addr + rt_args->GetArgsPos(), print_size, ss);
  args_str.emplace_back(ss.str());
  return;
}

std::vector<std::string> PrintAICoreArgs(const KernelContext *context) {
  std::stringstream ss;
  ss << "FFTS Plus launch AICore args: ";
  std::vector<std::string> msgs;
  msgs.emplace_back(ss.str());
  std::vector<std::string> args_str;
  PrintArgs(context, args_str);
  msgs.insert(msgs.cend(), args_str.cbegin(), args_str.cend());
  return msgs;
}
REGISTER_KERNEL(FFTSUpdateAICoreArgs)
    .RunFunc(FFTSUpdateAICoreArgs)
    .OutputsCreator(CreateFlushData)
    .TracePrinter(PrintAICoreArgs);

ge::graphStatus SetNodeSkipCtx(KernelContext *context) {
  auto discard_holder = context->GetInputValue<SkipCtxRecord *>(static_cast<size_t>(SkipInKey::DISCARD_HOLDER));
  FE_ASSERT_NOTNULL(discard_holder);
  auto ctx_type = context->GetInputValue<uint32_t>(static_cast<size_t>(SkipInKey::CTX_TYPE));
  auto ctx_ids = context->GetInputPointer<ContinuousVector>(static_cast<size_t>(SkipInKey::CTX_ID));
  FE_ASSERT_NOTNULL(ctx_ids);
  auto ctx_id_vec = reinterpret_cast<const uint32_t *>(ctx_ids->GetData());
  size_t ctx_size = ctx_ids->GetSize();
  for (size_t i = 0; i < ctx_size; ++i) {
    GELOGD("Set skip node context id: %u type: %u.", ctx_id_vec[i], ctx_type);
    FE_ASSERT_TRUE(discard_holder->SetSkipCtx(ctx_id_vec[i], ctx_type));
  }

  auto atom_ctx_ids = context->GetInputPointer<ContinuousVector>(static_cast<size_t>(SkipInKey::ATOMIC_CTX_ID));
  FE_ASSERT_NOTNULL(atom_ctx_ids);
  ctx_id_vec = reinterpret_cast<const uint32_t *>(atom_ctx_ids->GetData());
  ctx_size = atom_ctx_ids->GetSize();
  for (size_t i = 0; i < ctx_size; ++i) {
    GELOGD("Set skip node with atomic ctx id: %u.", ctx_id_vec[i]);
    FE_ASSERT_TRUE(discard_holder->SetSkipCtx(ctx_id_vec[i], RT_CTX_TYPE_AIV));
  }

  for (size_t i = 0U; i < kMaxCmoType; ++i) {
    auto cmo_ctx_ids =
        context->GetInputPointer<gert::ContinuousVector>(static_cast<size_t>(SkipInKey::PREFETCH_CTX_ID) + i);
    FE_ASSERT_NOTNULL(cmo_ctx_ids);
    ctx_id_vec = reinterpret_cast<const uint32_t *>(cmo_ctx_ids->GetData());
    ctx_size = cmo_ctx_ids->GetSize();
    for (size_t j = 0; j < ctx_size; ++j) {
      uint32_t cmo_type = static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA + i);
      GELOGD("Set skip node cmo ctx id:%u, type:%u.", ctx_id_vec[j], cmo_type);
      FE_ASSERT_TRUE(discard_holder->SetSkipCtx(ctx_id_vec[j], cmo_type));
    }
  }
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(SetNodeSkipCtx).RunFunc(SetNodeSkipCtx);

ge::graphStatus ReportRollbackError(KernelContext *context) {
  (void)context;
  KLOGE("AiCore tiling failed, and the rollback for aicpu also failed.");
  return ge::GRAPH_FAILED;
}
REGISTER_KERNEL(ReportRollbackError).RunFunc(ReportRollbackError);

ge::graphStatus ExpandDfxWorkspaceSize(KernelContext *context) {
  auto workspace = context->MutableInputPointer<gert::TypedContinuousVector<size_t>>(0U);
  FE_ASSERT_NOTNULL(workspace);
  auto buffer_size = context->GetInputValue<size_t>(1U);
  size_t work_size = workspace->GetSize();
  if (work_size == 0 || buffer_size == 0) {
    KLOGW("Work/Buffer size %zu/%ld is zero.", work_size, buffer_size);
    return ge::GRAPH_SUCCESS;
  }
  auto work_vec = reinterpret_cast<size_t *>(workspace->MutableData());
  KLOGD("Node expands dfx workspace size to %zu with %ld.", work_vec[0], buffer_size);
  FE_ASSERT_TRUE(!ge::AddOverflow(work_vec[0], buffer_size, work_vec[0]));
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(ExpandDfxWorkspaceSize).RunFunc(ExpandDfxWorkspaceSize);
}  // namespace

bool InitCtxIoAddrs(size_t index, const gert::GertTensorData *tensor_data, const AICoreThreadParam *task_param,
                    AICoreSubTaskFlush *flush_data, uintptr_t *args_host_data) {
  FE_ASSERT_NOTNULL(tensor_data->GetAddr());
  const uintptr_t data_base = ge::PtrToValue(tensor_data->GetAddr());
  size_t tensor_size = tensor_data->GetSize();
  size_t io_index = flush_data->need_mode_addr ? (index - 1) : index;
  for (uint32_t i = 0U; i < flush_data->thread_dim; ++i) {
    const size_t ctx_io_idx = (flush_data->param_ptr_offset * i) + index;
    GELOGD("Addr base:0x%lx, io index:%zu, thread:%u, thread_offset:%lu, args index:%zu, tensor_size:%zu.", data_base,
           io_index, i, task_param->offset_vec[io_index], ctx_io_idx, tensor_size);
    uint64_t offset = task_param->offset_vec[io_index] * i;
    FE_ASSERT_TRUE(offset < tensor_size);
    args_host_data[ctx_io_idx] = (data_base + offset);
    if (io_index < task_param->input_num) {
      flush_data->input_addr_vv[io_index][i] = data_base;
      flush_data->input_offset[io_index] = task_param->offset_vec[io_index];
    } else if (io_index < task_param->input_output_num) {
      flush_data->output_addr_vv[io_index - task_param->input_num][i] = data_base;
      flush_data->output_offset[io_index] = task_param->offset_vec[io_index];
    }
  }
  return true;
}

bool InitCtxIoAddrs(const size_t index, const memory::FftsMemBlock *ffts_mem, const AICoreThreadParam *task_param,
                    AICoreSubTaskFlush *flush_data, uintptr_t *args_host_data) {
  for (uint32_t i = 0U; i < flush_data->thread_dim; ++i) {
    const size_t ctx_io_idx = (flush_data->param_ptr_offset * i) + index;
    FE_ASSERT_NOTNULL(ffts_mem->Addr(i));
    args_host_data[ctx_io_idx] = ge::PtrToValue(ffts_mem->Addr(i));  // l2 pool get thread [i]'s addr
    size_t io_index = flush_data->need_mode_addr ? (index - 1) : index;
    GELOGD("Addr base: 0x%lx, addr index: %zu, thread index: %u, args index: %zu", args_host_data[ctx_io_idx], io_index,
           i, ctx_io_idx);
    if (io_index < task_param->input_num) {
      flush_data->input_addr_vv[io_index][i] = args_host_data[ctx_io_idx];
    } else if (io_index < task_param->input_output_num) {
      flush_data->output_addr_vv[io_index - task_param->input_num][i] = args_host_data[ctx_io_idx];
    }
  }
  return true;
}

void InitL1WorkAddrs(const size_t index, const void *addr, AICoreSubTaskFlush *flush_data, uintptr_t *args_host_data) {
  for (uint32_t i = 0U; i < flush_data->thread_dim; ++i) {
    const size_t ctx_io_idx = (flush_data->param_ptr_offset * i) + index;
    args_host_data[ctx_io_idx] = ge::PtrToValue(addr);
    GELOGD("Addr base: 0x%lx, addr index: %zu, thread index: %u, args index: %zu", args_host_data[ctx_io_idx], index, i,
           ctx_io_idx);
  }
}

void InitOpTiling(const size_t index, const AICoreSubTaskFlush *flush_data, uintptr_t *args_host_data,
                  size_t tiling_offset, const void *args_addr) {
  const uintptr_t data_base = ge::PtrToValue(args_addr);
  for (uint32_t i = 0U; i < flush_data->thread_dim; ++i) {
    const auto data_pos = (i < (flush_data->thread_dim - 1U)) ? 0U : tiling_offset;
    GELOGD("Addr base: 0x%lx, addr index: %zu, thread index: %u, thread addr offset: 0x%lx, args index: %zu", data_base,
           index, i, data_pos, (flush_data->param_ptr_offset * i) + index);
    const size_t ctx_io_idx = (flush_data->param_ptr_offset * i) + index;
    args_host_data[ctx_io_idx] = (data_base + data_pos);
  }
}

}  // namespace kernel
}  // namespace gert

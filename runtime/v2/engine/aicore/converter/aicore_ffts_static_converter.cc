/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aicore_ffts_node_converter.h"
#include "aicore_node_converter.h"
#include "engine/node_converter_utils.h"
#include "engine/aicore/fe_rt2_common.h"
#include "engine/ffts_plus/converter/ffts_plus_common.h"
#include "graph_builder/bg_infer_shape.h"
#include "graph_builder/bg_tiling.h"
#include "engine/aicore/converter/bg_kernel_launch.h"
#include "aicore_compile_results.h"
#include "runtime/rt_model.h"
#include "engine/aicore/kernel/aicore_update_kernel.h"
#include "engine/aicore/kernel/rt_ffts_plus_launch_args.h"
#include "register/op_tiling/op_tiling_constants.h"
#include "exe_graph/lowering/data_dependent_interpreter.h"
namespace gert {
namespace {
ge::graphStatus CollectNodeCmoInfo(const ge::NodePtr &node, std::vector<bg::ValueHolderPtr>& inputs,
                                   uint32_t window_size) {
  // CMO IO INDEX AND CONTEXT ID
  for (size_t i = 0; i < CMO_IDX_KEY.size(); ++i) {
    auto &key = CMO_IDX_KEY[i];
    std::vector<int32_t> io_index_vec;
    (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), key, io_index_vec);
    auto index_holder = bg::CreateContVecHolder(io_index_vec);
    inputs.emplace_back(index_holder);
    std::vector<uint32_t> ctx_id_vec;
    uint32_t ctx_type = static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA) + i;
    std::string data_prof_name = node->GetName() + "_" + CMO_OPERATION[i];
    for (auto index : io_index_vec) {
      ge::GeTensorDescPtr desc_ptr = nullptr;
      if (i == 0) {
        desc_ptr = node->GetOpDesc()->MutableInputDesc(index);
      } else {
        desc_ptr = node->GetOpDesc()->MutableOutputDesc(index);
      }
      FE_ASSERT_NOTNULL(desc_ptr);
      std::vector<uint32_t> tmp_vec;
      (void)ge::AttrUtils::GetListInt(desc_ptr, kTensorCtxId, tmp_vec);
      ctx_id_vec.insert(ctx_id_vec.end(), tmp_vec.begin(), tmp_vec.end());
    }
    if (ctx_id_vec.size() != (window_size * io_index_vec.size())) {
      GELOGE(ge::FAILED, "Ctx num[%zu] not equal with [%zu].", ctx_id_vec.size(), (window_size * io_index_vec.size()));
      return ge::GRAPH_FAILED;
    }
    auto ctx_holder = bg::CreateContVecHolder(ctx_id_vec);
    inputs.emplace_back(ctx_holder);
    if (!ctx_id_vec.empty()) {
      (void)ge::AttrUtils::SetListInt(node->GetOpDesc(), kDataProfCtxIdV + key, ctx_id_vec);
      (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kDataProfName + key, data_prof_name);
      (void)ge::AttrUtils::SetInt(node->GetOpDesc(), kDataProfType + key, ctx_type);
    }
  }
  return ge::GRAPH_SUCCESS;
}

bool LoweringAICorePostProc(const ge::NodePtr &node, std::vector<bg::DevMemValueHolderPtr> &output_addrs,
                            std::vector<bg::ValueHolderPtr> &free_holder_vec) {
  if (!node->GetOpDesc()->SetExtAttr(kFftsFreeVecHolder, std::move(free_holder_vec))) {
    return false;
  }
  // make sure free after launch
  std::vector<bg::ValueHolderPtr> alloc_holder_vec;
  alloc_holder_vec.insert(alloc_holder_vec.cend(), output_addrs.cbegin(), output_addrs.cend());
  if (!node->GetOpDesc()->SetExtAttr(kFftsAllocVecHolder, std::move(alloc_holder_vec))) {
    return false;
  }
  return true;
}

bg::ValueHolderPtr UpdateStaticManunalContext(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
    bg::ValueHolderPtr flush_data) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(flush_data);
  inputs.emplace_back(lower_input.task_info);
  uint32_t context_id = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kContextId, context_id);
  inputs.emplace_back(bg::ValueHolder::CreateConst(&context_id, sizeof(context_id)));
  if (CollectNodeCmoInfo(node, inputs, 1U) != ge::GRAPH_SUCCESS) {
    return nullptr;
  }
  return bg::ValueHolder::CreateSingleDataOutput("StaManualUpdateContext", inputs);
}

std::vector<bg::ValueHolderPtr> AICoreUpdateArgs(const FFTSLowerInput &lower_input,
    const std::vector<bg::DevMemValueHolderPtr> &output_addrs, const bg::ValueHolderPtr sink_ret,
    const bg::ValueHolderPtr workspaces_addr) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(workspaces_addr);
  inputs.emplace_back(sink_ret);
  inputs.emplace_back(lower_input.args_para);
  size_t in_num = lower_input.input_addrs.size();
  inputs.emplace_back(bg::ValueHolder::CreateConst(&in_num, sizeof(in_num)));
  size_t out_num = output_addrs.size();
  inputs.emplace_back(bg::ValueHolder::CreateConst(&out_num, sizeof(out_num)));
  inputs.insert(inputs.cend(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  inputs.insert(inputs.cend(), output_addrs.cbegin(), output_addrs.cend());
  return bg::ValueHolder::CreateDataOutput("FFTSUpdateStaAICoreArgs", inputs,
                                           static_cast<size_t>(kernel::StaArgsOutKey::kNUM));
}

bg::ValueHolderPtr UpdateStaticManualDataDumpInfo(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
                                                  const std::vector<bg::DevMemValueHolderPtr> &output_addrs) {
  if (!IsDataDumpOpen()) {
    return nullptr;
  }

  std::vector<bg::ValueHolderPtr> inputs;
  // THREAD_ID
  uint32_t thread_id = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kThreadId, thread_id);
  inputs.emplace_back(bg::ValueHolder::CreateConst(&thread_id, sizeof(thread_id)));
  // CONTEXT_ID
  uint32_t context_id = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kContextId, context_id);
  inputs.emplace_back(bg::ValueHolder::CreateConst(&context_id, sizeof(context_id)));
  // IN_NUM
  size_t in_num = lower_input.input_addrs.size();
  inputs.emplace_back(bg::ValueHolder::CreateConst(&in_num, sizeof(in_num)));
  // OUT_NUM
  size_t out_num = output_addrs.size();
  inputs.emplace_back(bg::ValueHolder::CreateConst(&out_num, sizeof(out_num)));
  // IO_START
  // INPUT_SHAPES_SIZE
  auto input_shapes = CreateInputOutputShapes(true, false, node->GetOpDesc());
  FE_RET_NULL_RET_IF(input_shapes.empty(), "Node input shapes is empty.");
  auto input_shapes_sizes = CalcInputOutputTensorSize(true, false, node, input_shapes);
  FE_RET_NULL_RET_IF(input_shapes_sizes.empty() || input_shapes_sizes.size() != in_num,
                     "Node input shapes sizes is empty or size not same as in_num.");
  inputs.insert(inputs.cend(), input_shapes_sizes.cbegin(), input_shapes_sizes.cend());
  // OUTPUT_SHAPES_SIZE
  auto output_orishapes = CreateInputOutputShapes(false, false, node->GetOpDesc());
  FE_RET_NULL_RET_IF(output_orishapes.empty(), "Node output shapes is empty.");
  auto output_shapes_sizes = CalcInputOutputTensorSize(false, false, node, output_orishapes);
  FE_RET_NULL_RET_IF(output_shapes_sizes.empty() || output_shapes_sizes.size() != out_num,
                     "Node output shapes sizes is empty or size not same as out_num.");
  inputs.insert(inputs.cend(), output_shapes_sizes.cbegin(), output_shapes_sizes.cend());
  // IO_ADDRS
  inputs.insert(inputs.cend(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  inputs.insert(inputs.cend(), output_addrs.cbegin(), output_addrs.cend());

  return bg::ValueHolder::CreateVoid<bg::ValueHolder>("StaticUpdateManualDataDumpInfo", inputs);
}

bg::ValueHolderPtr UpdateStaticManualExceptionDumpInfo(const FFTSLowerInput &lower_input,
                                                       const bg::ValueHolderPtr &workspace_addrs) {
  if (!IsExceptionDumpOpen()) {
    return nullptr;
  }

  std::vector<bg::ValueHolderPtr> inputs;
  // WORKSPACE
  inputs.emplace_back(workspace_addrs);
  // ARGS_PARA
  inputs.emplace_back(lower_input.args_para);
  return bg::ValueHolder::CreateVoid<bg::ValueHolder>("StaticManualUpdateExceptionDumpInfo", inputs);
}

bg::ValueHolderPtr UpdateStaticAutoContext(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
                                           bg::ValueHolderPtr flush_data) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(flush_data);
  inputs.emplace_back(lower_input.task_info);
  vector<uint32_t> blk_dim_vec;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), ge::TVM_ATTR_NAME_THREAD_BLOCKDIM, blk_dim_vec);
  uint32_t blk_dim = 0;
  if (!blk_dim_vec.empty()) {
    blk_dim = blk_dim_vec[0];
  }
  inputs.emplace_back(bg::ValueHolder::CreateConst(&blk_dim, sizeof(blk_dim)));
  std::vector<uint32_t> ctx_id_vec;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  auto ctx_holder = bg::CreateContVecHolder(ctx_id_vec);
  inputs.emplace_back(ctx_holder);
  uint32_t window_size = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kFFTSWindowSize, window_size);
  if (CollectNodeCmoInfo(node, inputs, window_size) != ge::GRAPH_SUCCESS) {
    return nullptr;
  }
  return bg::ValueHolder::CreateSingleDataOutput("StaAutoUpdateContext", inputs);
}

std::vector<bg::ValueHolderPtr> AICoreUpdateAutoArgs(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
    const std::vector<bg::DevMemValueHolderPtr> &output_addrs, const bg::ValueHolderPtr sink_ret,
    const bg::ValueHolderPtr workspaces_addr) {
  std::vector<int64_t> thread_addr_offset;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), kThreadAddrOffset, thread_addr_offset);
  auto thread_offset = bg::CreateContVecHolder(thread_addr_offset);

  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(workspaces_addr);
  inputs.emplace_back(sink_ret);
  inputs.emplace_back(lower_input.args_para);
  inputs.emplace_back(lower_input.thread_dim);
  inputs.emplace_back(lower_input.window_size);
  inputs.emplace_back(thread_offset);
  size_t in_num = lower_input.input_addrs.size();
  inputs.emplace_back(bg::ValueHolder::CreateConst(&in_num, sizeof(in_num)));
  size_t out_num = output_addrs.size();
  inputs.emplace_back(bg::ValueHolder::CreateConst(&out_num, sizeof(out_num)));
  inputs.insert(inputs.cend(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  inputs.insert(inputs.cend(), output_addrs.cbegin(), output_addrs.cend());
  return bg::ValueHolder::CreateDataOutput("FFTSUpdateAutoAICoreArgs", inputs,
                                           static_cast<size_t>(kernel::StaArgsOutKey::kNUM));
}

bg::ValueHolderPtr UpdateStaticAutoDataDumpInfo(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
                                                const std::vector<bg::DevMemValueHolderPtr> &output_addrs) {
  if (!IsDataDumpOpen()) {
    return nullptr;
  }

  uint32_t thread_dim = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kFFTSThreadDim, thread_dim);
  uint32_t window_size = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kFFTSWindowSize, window_size);
  if (thread_dim == 0 || window_size == 0) {
    GELOGE(ge::FAILED, "Node[%s] threaddim[%u]/windowsize[%u] is invalid.", node->GetName().c_str(),
           thread_dim, window_size);
    return nullptr;
  }
  std::vector<bg::ValueHolderPtr> inputs;
  // THREAD_DIM to get threadid
  inputs.emplace_back(bg::ValueHolder::CreateConst(&thread_dim, sizeof(thread_dim)));
  // WINDOW_SIZE
  inputs.emplace_back(bg::ValueHolder::CreateConst(&window_size, sizeof(window_size)));
  // AICORE_CTX
  std::vector<uint32_t> ctx_id_vec;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  auto ctx_holder = bg::CreateContVecHolder(ctx_id_vec);
  inputs.emplace_back(ctx_holder);
  // THREAD_ADDR_OFFSET
  std::vector<int64_t> thread_addr_offset;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), kThreadAddrOffset, thread_addr_offset);
  auto thread_offset = bg::CreateContVecHolder(thread_addr_offset);
  inputs.emplace_back(thread_offset);
  // IN_NUM
  size_t in_num = lower_input.input_addrs.size();
  inputs.emplace_back(bg::ValueHolder::CreateConst(&in_num, sizeof(in_num)));
  // OUT_NUM
  size_t out_num = output_addrs.size();
  inputs.emplace_back(bg::ValueHolder::CreateConst(&out_num, sizeof(out_num)));
  // IO_START
  // INPUT_ORI_SHAPES_SIZE
  auto input_orishapes = CreateInputOutputShapes(true, true, node->GetOpDesc());
  FE_RET_NULL_RET_IF(input_orishapes.empty(), "Node input ori shapes size is empty.");
  auto input_orishapes_sizes = CalcInputOutputTensorSize(true, true, node, input_orishapes);
  FE_RET_NULL_RET_IF(input_orishapes_sizes.empty() || input_orishapes_sizes.size() != in_num,
                     "Node input ori shapes sizes is empty or size not same as in_num.");
  inputs.insert(inputs.cend(), input_orishapes_sizes.cbegin(), input_orishapes_sizes.cend());
  // OUTPUT_ORI_SHAPES_SIZE
  auto output_orishapes = CreateInputOutputShapes(false, true, node->GetOpDesc());
  FE_RET_NULL_RET_IF(output_orishapes.empty(), "Node output ori shapes size is empty.");
  auto output_orishapes_sizes = CalcInputOutputTensorSize(false, true, node, output_orishapes);
  FE_RET_NULL_RET_IF(output_orishapes_sizes.empty() || output_orishapes_sizes.size() != out_num,
                     "Node output ori shapes sizes is empty or size not same as out_num.");
  inputs.insert(inputs.cend(), output_orishapes_sizes.cbegin(), output_orishapes_sizes.cend());
  // IO_ADDRS
  inputs.insert(inputs.cend(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  inputs.insert(inputs.cend(), output_addrs.cbegin(), output_addrs.cend());

  return bg::ValueHolder::CreateVoid<bg::ValueHolder>("StaticUpdateAutoDataDumpInfo", inputs);
}

bg::ValueHolderPtr UpdateStaticAutoExceptionDumpInfo(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
                                                     const bg::ValueHolderPtr &workspace_addrs) {
  if (!IsExceptionDumpOpen()) {
    return nullptr;
  }

  std::vector<bg::ValueHolderPtr> inputs;
  // THREAD_DIM
  uint32_t thread_dim = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kFFTSThreadDim, thread_dim);
  inputs.emplace_back(bg::ValueHolder::CreateConst(&thread_dim, sizeof(thread_dim)));
  // WORKSPACE
  inputs.emplace_back(workspace_addrs);
  // ARGS_PARA
  inputs.emplace_back(lower_input.args_para);
  return bg::ValueHolder::CreateVoid<bg::ValueHolder>("StaticAutoUpdateExceptionDumpInfo", inputs);
}

LowerResult LoweringFFTSManualAiCoreNode(const ge::NodePtr &node, const FFTSLowerInput &lower_input) {
  GELOGD("Lowering FFTS Plus static manual node[%s].", node->GetName().c_str());
  // . alloc workspace && output memory
  auto all_workspace = ConvertWorkspaceSize(node);
  FE_RET_ERR_RET_IF((all_workspace == nullptr), "Create workspace holder failed.");
  auto workspaces_addr = bg::AllocWorkspaceMem(kOnDeviceHbm, all_workspace, *(lower_input.global_data));
  FE_RET_ERR_RET_IF((workspaces_addr == nullptr), "Workspace address is null.");
  // . output shape
  auto output_shapes = CreateOutputShapes(node->GetOpDesc());
  FE_RET_ERR_RET_IF(output_shapes.empty(), "Node output size is 0.");
  auto output_sizes = CalcTensorSize(node, output_shapes);
  auto output_addrs = AllocOutputMemory(kOnDeviceHbm, node, output_sizes, *(lower_input.global_data));
  CONVERTER_CHECK_HOLDERS_ALL_OK(output_addrs, output_sizes.size());
  // . sink bin for FFTS node
  std::vector<bg::ValueHolderPtr> tiling_ret;
  auto sink_ret = SinkBinForFFTSAicore(node, tiling_ret);
  FE_RET_ERR_RET_IF((sink_ret == nullptr), "Sink FFTS manual node bin failed.");

  // . update args and context
  auto args_ret = AICoreUpdateArgs(lower_input, output_addrs, sink_ret, workspaces_addr);
  CONVERTER_CHECK_HOLDERS_ALL_OK(args_ret, static_cast<size_t>(kernel::StaArgsOutKey::kNUM));

  // . update context
  auto update_ret = UpdateStaticManunalContext(node, lower_input,
      args_ret[static_cast<size_t>(kernel::StaArgsOutKey::FLUSH_DATA)]);
  FE_RET_ERR_RET_IF((update_ret == nullptr), "Update manual node context failed.");
  update_ret->RefFrom(lower_input.task_info);

  // . data dump info
  auto data_dump_ret = UpdateStaticManualDataDumpInfo(node, lower_input, output_addrs);
  if (data_dump_ret != nullptr) {
    bg::ValueHolder::AddDependency(data_dump_ret, update_ret);
  }

  // . exception dump info
  auto exception_dump_ret = UpdateStaticManualExceptionDumpInfo(lower_input, workspaces_addr);
  if (exception_dump_ret != nullptr) {
    bg::ValueHolder::AddDependency(exception_dump_ret, update_ret);
  }

  // . free memory, add dependency
  auto free_holder = bg::FreeWorkspaceMem(kOnDeviceHbm, workspaces_addr);
  std::vector<bg::ValueHolderPtr> free_holder_vec = { free_holder };
  if (!LoweringAICorePostProc(node, output_addrs, free_holder_vec)) {
    return {HyperStatus::ErrorStatus("AICore manual post proc failed."), {}, {}, {}};
  }
  return {HyperStatus::Success(), {update_ret}, output_shapes, output_addrs};
}

LowerResult LoweringFFTSAutoAiCoreNode(const ge::NodePtr &node, const FFTSLowerInput &lower_input) {
  GELOGD("Lowering FFTS Plus static auto node[%s].", node->GetName().c_str());
  // . alloc workspace && output memory
  auto workspace_sizes = ConvertWorkspaceSize(node);
  FE_RET_ERR_RET_IF((workspace_sizes == nullptr), "Create workspace holder failed.");
  auto workspaces_addr = bg::AllocateBatchFftsMems(lower_input.ffts_mem_allocator, workspace_sizes,
                                                   node->GetOpDesc()->GetStreamId());
  FE_RET_ERR_RET_IF((workspaces_addr == nullptr), "Workspace address is null.");
  // . output shape
  auto output_shapes = CreateOutputShapes(node->GetOpDesc());
  FE_RET_ERR_RET_IF(output_shapes.empty(), "Node output size is 0.");
  auto output_sizes = CalcTensorSize(node, output_shapes);
  auto output_addrs = AllocOutputMemory(kOnDeviceHbm, node, output_sizes, *(lower_input.global_data));
  CONVERTER_CHECK_HOLDERS_ALL_OK(output_addrs, output_sizes.size());
  // . sink bin for FFTS node
  auto sink_ret = SinkFFTSStaAutoNodeBin(node);
  FE_RET_ERR_RET_IF((sink_ret == nullptr), "Sink FFTS auto node bin failed.");

  // . update args and context
  auto args_ret = AICoreUpdateAutoArgs(node, lower_input, output_addrs, sink_ret, workspaces_addr);
  CONVERTER_CHECK_HOLDERS_ALL_OK(args_ret, static_cast<size_t>(kernel::StaArgsOutKey::kNUM));

  // . update context
  auto update_ret = UpdateStaticAutoContext(node, lower_input,
      args_ret[static_cast<size_t>(kernel::StaArgsOutKey::FLUSH_DATA)]);
  FE_RET_ERR_RET_IF((update_ret == nullptr), "Update auto node context failed.");
  update_ret->RefFrom(lower_input.task_info);

  // . data dump info
  auto data_dump_ret = UpdateStaticAutoDataDumpInfo(node, lower_input, output_addrs);
  if (data_dump_ret != nullptr) {
    bg::ValueHolder::AddDependency(data_dump_ret, update_ret);
  }

  // . exception dump info
  auto exception_dump_ret = UpdateStaticAutoExceptionDumpInfo(node, lower_input, workspaces_addr);
  if (exception_dump_ret != nullptr) {
    bg::ValueHolder::AddDependency(exception_dump_ret, update_ret);
  }

  // . free memory, add dependency
  auto free_holder = bg::FreeWorkspaceMem(kOnDeviceHbm, workspaces_addr);
  std::vector<bg::ValueHolderPtr> free_holder_vec = { free_holder };
  if (!LoweringAICorePostProc(node, output_addrs, free_holder_vec)) {
    return {HyperStatus::ErrorStatus("AICore auto post proc failed."), {}, {}, {}};
  }
  return {HyperStatus::Success(), {update_ret}, output_shapes, output_addrs};
}
}  // namespace

LowerResult LoweringFFTSAiCoreStaNode(const ge::NodePtr &node, const FFTSLowerInput &lower_input) {
  if (node->GetOpDesc()->HasAttr(kFFTSThreadDim)) {
    return LoweringFFTSAutoAiCoreNode(node, lower_input);
  } else {
    return LoweringFFTSManualAiCoreNode(node, lower_input);
  }
}
}  // namespace gert

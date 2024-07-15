/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aicore_ffts_node_converter.h"
#include "aicore_compile_results.h"
#include "aicore_node_converter.h"
#include "engine/ffts_plus/converter/ffts_plus_common.h"
#include "graph_builder/bg_infer_shape.h"
#include "graph_builder/bg_tiling.h"
#include "graph_builder/bg_condition.h"
#include "graph_builder/bg_kernel_launch.h"
#include "graph_builder/bg_platform.h"
#include "engine/aicore/kernel/aicore_update_kernel.h"
#include "engine/aicore/kernel/rt_ffts_plus_launch_args.h"
#include "engine/aicore/fe_rt2_common.h"
#include "engine/node_converter_utils.h"
#include "register/op_tiling/op_tiling_constants.h"
#include "exe_graph/runtime/data_dependent_interpreter.h"
namespace gert {
namespace {
  const std::vector<std::string> CMO_CTX_KEY = {"_data_prefetch_ctx_id_list", "_invalid_ctx_id_list",
                                              "_write_back_ctx_id_list"};
  const uint8_t kMaxMempoolTypeSize = 2;
}

bg::ValueHolderPtr CalAutoThreadParam(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
    std::vector<bg::ValueHolderPtr> &thread_ret, const bg::ValueHolderPtr &workspaces_size,
    std::vector<bg::ValueHolderPtr> &tiling_ret) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(lower_input.thread_dim);
  inputs.emplace_back(workspaces_size);

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  auto in_idx_holder = bg::CreateContVecHolder(input_tensor_indexes);
  inputs.emplace_back(in_idx_holder);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::IN_SHAPES)]);

  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  auto out_idx_holder = bg::CreateContVecHolder(output_tensor_indexes);
  inputs.emplace_back(out_idx_holder);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::OUT_SHAPES)]);
  inputs.emplace_back(tiling_ret[TilingContext::kOutputBlockDim]);
  inputs.emplace_back(
      tiling_ret[static_cast<size_t>(TilingContext::kOutputNum) + static_cast<size_t>(TilingContext::kOutputBlockDim)]);
  inputs.emplace_back(tiling_ret[TilingContext::kOutputScheduleMode]);
  return bg::ValueHolder::CreateSingleDataOutput("AICoreGetAutoThreadParam", inputs);
}

void InsertCMOCtxList(const ge::NodePtr &node, std::vector<bg::ValueHolderPtr> &inputs) {
  size_t window_size = 0;
  for (size_t i = 0; i < CMO_CTX_KEY.size(); ++i) {
    auto &key = CMO_CTX_KEY[i];
    std::vector<std::vector<int64_t>> ctx_id_vv;
    std::vector<uint32_t> ctx_id_vec;
    uint32_t ctx_type = static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA) + i;
    std::string data_prof_name = node->GetName() + "_" + CMO_OPERATION[i];
    (void)ge::AttrUtils::GetListListInt(node->GetOpDesc(), key, ctx_id_vv);
    size_t col_size = 0;
    if (!ctx_id_vv.empty()) {
      window_size = ctx_id_vv.size();
      col_size = ctx_id_vv[0].size();
    }
    ctx_id_vec.resize(window_size * col_size);
    for (size_t i = 0; i < ctx_id_vv.size(); ++i) {
      for (size_t j = 0; (j < col_size) && (j < ctx_id_vv[i].size()); ++j) {
        ctx_id_vec[window_size * j + i] = static_cast<uint32_t>(ctx_id_vv[i][j]);
        GELOGD("Set pos:%zu, context id:%ld.", window_size * j + i, ctx_id_vv[i][j]);
      }
    }
    auto ctx_holder = bg::CreateContVecHolder(ctx_id_vec);
    inputs.emplace_back(ctx_holder);
    if (!ctx_id_vec.empty()) {
      (void)ge::AttrUtils::SetListInt(node->GetOpDesc(), kDataProfCtxIdV + key, ctx_id_vec);
      (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kDataProfName + key, data_prof_name);
      (void)ge::AttrUtils::SetInt(node->GetOpDesc(), kDataProfType + key, ctx_type);
    }
  }
  // ORI_WINDOW_SIZE_KEY
  inputs.emplace_back(bg::ValueHolder::CreateConst(&window_size, sizeof(window_size)));
  return;
}

bg::ValueHolderPtr UpdateAicoreContext(const std::vector<bg::ValueHolderPtr> &const_val,
    const FFTSLowerInput &lower_input, std::vector<bg::ValueHolderPtr> &thread_ret, bg::ValueHolderPtr &flush_data,
    bg::ValueHolderPtr &reuse_ret) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(flush_data);
  inputs.emplace_back(const_val[static_cast<uint32_t>(NodeConstVal::CTX_ID)]);

  // FIRST_INPUT_SLICE_KEY~LAST_OUTPUT_SLICE_KEY
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::IN_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_IN_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::OUT_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_OUT_SHAPES)]);
  // PREFETCH_TENSOR_KEY
  inputs.emplace_back(const_val[static_cast<uint32_t>(NodeConstVal::PREFETCH_IDX)]);
  inputs.emplace_back(const_val[static_cast<uint32_t>(NodeConstVal::INVALID_IDX)]);
  inputs.emplace_back(const_val[static_cast<uint32_t>(NodeConstVal::WRITEBACK_IDX)]);
  // PREFETCH_CTX_KEY ~ ORI_WINDOW_SIZE_KEY
  inputs.emplace_back(const_val[static_cast<uint32_t>(NodeConstVal::PREFETCH_CTX_ID)]);
  inputs.emplace_back(const_val[static_cast<uint32_t>(NodeConstVal::INVALID_CTX_ID)]);
  inputs.emplace_back(const_val[static_cast<uint32_t>(NodeConstVal::WRITEBACK_CTX_ID)]);
  inputs.emplace_back(const_val[static_cast<uint32_t>(NodeConstVal::ORI_WINDOW_SIZE)]);
  // DATA_PARAMS_KEY
  size_t total_size = 0;
  auto vec_holder = ContinuousVector::Create<kernel::DataContextParam>(kernel::kMaxIndexNum, total_size);
  FE_ASSERT_NOTNULL(vec_holder);
  auto vec = reinterpret_cast<ContinuousVector *>(vec_holder.get());
  FE_ASSERT_NOTNULL(vec);
  auto param_holder = bg::ValueHolder::CreateConst(vec, total_size);
  inputs.emplace_back(param_holder);
  inputs.emplace_back(lower_input.task_info);
  inputs.emplace_back(reuse_ret);
  return bg::ValueHolder::CreateVoid<bg::ValueHolder>("AICoreUpdateContext", inputs);
}
bg::ValueHolderPtr GetDependInputIndex(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
                                       std::vector<size_t> &depend_index) {
  DataDependentInterpreter ddi(node->GetOpDesc(), lower_input.global_data->GetSpaceRegistries());
  size_t input_size = lower_input.input_shapes.size();
  for (size_t i = 0; i < input_size; ++i) {
    bool is_data_dependent = false;
    auto ret = ddi.IsDataDependent(static_cast<int32_t>(i), is_data_dependent);
    FE_ASSERT_TRUE(ret == ge::SUCCESS);
    bool is_tiling_dependent = false;
    if (!is_data_dependent) {
      ret = ddi.IsTilingInputDataDependent(static_cast<int32_t>(i), is_tiling_dependent);
      FE_ASSERT_TRUE(ret == ge::SUCCESS);
    }
    GELOGD("Node:%s input:%zu data/tiling depend flag:%d/%d.", node->GetName().c_str(), i, is_data_dependent,
           is_tiling_dependent);
    is_data_dependent |= is_tiling_dependent;
    depend_index.emplace_back(is_data_dependent);
  }
  return bg::CreateContVecHolder(depend_index);
}

std::vector<bg::ValueHolderPtr> FFTSTiling(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
                                           std::vector<bg::ValueHolderPtr> &output_shapes,
                                           std::vector<bg::ValueHolderPtr> &thread_ret,
                                           std::vector<bg::ValueHolderPtr> &launch_arg) {
  std::vector<size_t> depend_index;
  auto depend_index_holder = GetDependInputIndex(node, lower_input, depend_index);
  std::vector<size_t> out_depend_index;
  size_t output_size = output_shapes.size();
  out_depend_index.resize(output_size, 0);
  auto out_depend_index_holder = bg::CreateContVecHolder(out_depend_index);
  if (out_depend_index_holder == nullptr) {
    return {};
  }
  auto platform_info = bg::AppendCoreTypeToPlatform(node, lower_input.global_data);
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(depend_index_holder);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::IN_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::ORI_IN_SHAPES)]);
  inputs.insert(inputs.cend(), lower_input.input_shapes.cbegin(), lower_input.input_shapes.cend());
  size_t input_size = lower_input.input_shapes.size();
  auto in_shapes = bg::ValueHolder::CreateDataOutput("UpdateFFTSTilingShape", inputs, input_size);
  for (size_t i = 0; i < input_size; ++i) {
    if (depend_index[i] == 1U) {
      in_shapes[i]->RefFrom(lower_input.input_shapes[i]);
    }
  }
  inputs.clear();
  inputs.emplace_back(out_depend_index_holder);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::OUT_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::ORI_OUT_SHAPES)]);
  auto out_shapes = bg::ValueHolder::CreateDataOutput("UpdateFFTSTilingShape", inputs, output_size);
  auto tiling_ret = bg::Tiling(node, in_shapes, out_shapes, platform_info, *(lower_input.global_data));
  CHECK_HOLDERS_ALL_OK_RET(tiling_ret, static_cast<size_t>(TilingContext::kOutputNum), return {});
  bg::ValueHolder::AddDependency(launch_arg[static_cast<size_t>(AllocFFTSArgOutputs::kTilingDataBase)],
                                 tiling_ret[TilingContext::kOutputTilingData]);
  tiling_ret[TilingContext::kOutputTilingData]->RefFrom(
      launch_arg[static_cast<size_t>(AllocFFTSArgOutputs::kTilingDataBase)]);
  bg::ValueHolderPtr cond = bg::ValueHolder::CreateSingleDataOutput("FFTSCheckTilingShapeEqual", thread_ret);
  auto tail_tiling_ret = bg::If<bg::ValueHolder>(cond,
      [&tiling_ret]() -> std::vector<bg::ValueHolderPtr> {
        return tiling_ret;
      },
      [&node, &launch_arg, &platform_info, &lower_input, &depend_index_holder, &out_depend_index_holder, &thread_ret,
       &input_size, &output_size, &depend_index]() -> std::vector<bg::ValueHolderPtr> {
        std::vector<bg::ValueHolderPtr> inputs = {depend_index_holder};
        inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_IN_SHAPES)]);
        inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_ORI_IN_SHAPES)]);
        inputs.insert(inputs.cend(), lower_input.input_shapes.cbegin(), lower_input.input_shapes.cend());
        auto last_in_shapes = bg::ValueHolder::CreateDataOutput("UpdateFFTSTilingShape", inputs, input_size);
        for (size_t i = 0; i < input_size; ++i) {
          if (depend_index[i] == 1U) {
            last_in_shapes[i]->RefFrom(lower_input.input_shapes[i]);
          }
        }
        inputs.clear();
        inputs.emplace_back(out_depend_index_holder);
        inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_OUT_SHAPES)]);
        inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_ORI_OUT_SHAPES)]);
        auto last_out_shapes = bg::ValueHolder::CreateDataOutput("UpdateFFTSTilingShape", inputs, output_size);
        auto tiling_ret = bg::Tiling(node, last_in_shapes, last_out_shapes, platform_info, *(lower_input.global_data));
        CHECK_HOLDERS_ALL_OK_RET(tiling_ret, static_cast<size_t>(TilingContext::kOutputNum), return {});
        bg::ValueHolder::AddDependency(launch_arg[static_cast<size_t>(AllocFFTSArgOutputs::kTailTilingDataBase)],
                                       tiling_ret[TilingContext::kOutputTilingData]);
        tiling_ret[TilingContext::kOutputTilingData]->RefFrom(
            launch_arg[static_cast<size_t>(AllocFFTSArgOutputs::kTailTilingDataBase)]);
        return tiling_ret;
      });
  tiling_ret.insert(tiling_ret.cend(), tail_tiling_ret.cbegin(), tail_tiling_ret.cend());
  tiling_ret.emplace_back(cond);
  GELOGD("Node[%s] FFTS plus tiling success.", node->GetName().c_str());
  return tiling_ret;
}

inline bool ConstructArgsInput(const ge::NodePtr &node, std::vector<bg::ValueHolderPtr> &inputs,
                               const bg::ValueHolderPtr &workspace_addrs, const bg::ValueHolderPtr &thread_para,
                               const FFTSLowerInput &lower_input) {
  inputs.emplace_back(workspace_addrs);
  uint32_t need_mode_addr = 0U;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kNeedModeAddr, need_mode_addr);
  inputs.emplace_back(bg::ValueHolder::CreateConst(&need_mode_addr, sizeof(need_mode_addr)));
  inputs.emplace_back(thread_para);
  auto in_mem_type_holder = bg::CreateContVecHolder(lower_input.mem_pool_types);
  if (in_mem_type_holder == nullptr) {
    GELOGE(ge::FAILED, "Node[%s] create input mem type holder failed.", node->GetName().c_str());
    return false;
  }
  inputs.emplace_back(in_mem_type_holder);

  const auto *mem_pool_types = node->GetOpDesc()->GetExtAttr<std::vector<uint32_t>>(kFtfsMemoryPoolType);
  if (mem_pool_types == nullptr) {
    GELOGE(ge::FAILED, "Node[%s] do not have mem pool type attr.", node->GetName().c_str());
    return false;
  }
  auto out_mem_type_holder = bg::CreateContVecHolder(*mem_pool_types);
  if (out_mem_type_holder == nullptr) {
    GELOGE(ge::FAILED, "Node[%s] create output mem type holder failed.", node->GetName().c_str());
    return false;
  }
  inputs.emplace_back(out_mem_type_holder);
  return true;
}

bg::ValueHolderPtr AICoreUpdateArgs(const ge::NodePtr &node, std::vector<bg::ValueHolderPtr> &inputs,
    const FFTSLowerInput &lower_input, const std::vector<bg::DevMemValueHolderPtr> &output_addrs,
    const bg::ValueHolderPtr sink_ret) {
  (void)node;
  inputs.emplace_back(lower_input.thread_dim);
  inputs.emplace_back(lower_input.window_size);
  inputs.emplace_back(sink_ret);
  inputs.emplace_back(lower_input.args_para);
  inputs.insert(inputs.cend(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  inputs.insert(inputs.cend(), output_addrs.cbegin(), output_addrs.cend());
  return bg::ValueHolder::CreateSingleDataOutput("FFTSUpdateAICoreArgs", inputs);
}

bg::ValueHolderPtr CalculateAllWorkSpace(std::vector<bg::ValueHolderPtr> &tiling_ret,
                                         const FFTSLowerInput &lower_input) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(lower_input.thread_dim);
  inputs.emplace_back(tiling_ret[TilingContext::kOutputWorkspace]);
  inputs.emplace_back(tiling_ret[static_cast<size_t>(TilingContext::kOutputNum) +
                                 static_cast<size_t>(TilingContext::kOutputWorkspace)]);
  return bg::ValueHolder::CreateSingleDataOutput("FFTSCalculateWorkSpace", inputs);
}

bg::ValueHolderPtr CalculateWorkSpaceAllocMemorySize(const std::vector<bg::ValueHolderPtr> &tiling_ret) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(tiling_ret[TilingContext::kOutputWorkspace]);
  inputs.emplace_back(tiling_ret[static_cast<size_t>(TilingContext::kOutputNum) +
                                 static_cast<size_t>(TilingContext::kOutputWorkspace)]);
  return bg::ValueHolder::CreateSingleDataOutput("FFTSCalculateFftsMemory", inputs);
}

bg::ValueHolderPtr CalculateOutputAllocMemorySize(const ge::NodePtr &node,
                                                  const std::vector<bg::ValueHolderPtr> &thread_ret,
                                                  const size_t &index) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::OUT_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_OUT_SHAPES)]);
  inputs.emplace_back(bg::ValueHolder::CreateConst(&index, sizeof(index)));

  auto shape_ret = bg::ValueHolder::CreateSingleDataOutput("FFTSCalculateOutputFftsMemory", inputs);

  auto td = node->GetOpDesc()->GetOutputDescPtr(static_cast <uint32_t>(index));
  if (td == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Node[%s(%s)] Invalid get outputdesc: %zu.",
           node->GetNamePtr(), node->GetTypePtr(), index);
    return nullptr;
  }
  return bg::CalcTensorSizeFromShape(td->GetDataType(), shape_ret);
}

std::vector<bg::ValueHolderPtr> CalculateOutputsAllocMemorySize(const ge::NodePtr &node,
                                                                const std::vector<bg::ValueHolderPtr> &thread_ret) {
  std::vector<bg::ValueHolderPtr> output_sizes;
  for (size_t i = 0; i < node->GetAllOutDataAnchorsSize(); ++i) {
    output_sizes.emplace_back(CalculateOutputAllocMemorySize(node, thread_ret, i));
  }
  return output_sizes;
}

ge::graphStatus CalcAICoreArgsMem(const ge::NodePtr &node, const LoweringGlobalData *global_data, size_t &total_size,
    size_t &pre_data_size, std::unique_ptr<uint8_t[]> &pre_data_ptr) {
  (void)global_data;
  RtFFTSKernelLaunchArgs::ComputeNodeDesc node_desc{};
  bool is_unknown = false;
  (void)ge::AttrUtils::GetBool(node->GetOpDesc(), kUnknownShapeFromFe, is_unknown);
  if (is_unknown || bg::IsUnkownShape(node->GetOpDesc())) {
    int64_t max_size = -1;
    if (!ge::AttrUtils::GetInt(node->GetOpDesc(), bg::kMaxTilingSize, max_size) || max_size < 0) {
      GELOGE(ge::PARAM_INVALID, "Node[%s(%s)] Invalid max tiling size: %ld.",
             node->GetNamePtr(), node->GetTypePtr(), max_size);
      return ge::GRAPH_FAILED;
    }
    auto aligned_max_size = ge::RoundUp(static_cast<uint64_t>(max_size), sizeof(uintptr_t));
    node_desc.max_tiling_data = aligned_max_size;
    node_desc.max_tail_tiling_data = aligned_max_size;
    node_desc.workspace_cap = kDefaultWorkspaceCap;
    node_desc.thread_num_max = kernel::kFFTSMaxThreadNum;
    if (node->GetOpDesc()->HasAttr(kAtomicCtxIdList)) {
      int64_t tiling_size = -1;
      if (!ge::AttrUtils::GetInt(node->GetOpDesc(), bg::kMaxAtomicCleanTilingSize, tiling_size) || tiling_size < 0) {
        GELOGE(ge::PARAM_INVALID, "Node[%s]Invalid atomic tiling size:%ld.", node->GetName().c_str(), tiling_size);
        return ge::GRAPH_FAILED;
      }
      aligned_max_size = ge::RoundUp(static_cast<uint64_t>(tiling_size), sizeof(uintptr_t));
      node_desc.need_atomic = true;
      node_desc.max_atom_tiling_data = aligned_max_size;
      node_desc.max_atom_tail_tiling_data = aligned_max_size;
      GELOGD("Node[%s] need atomic clean with max tiling size:%zu.", node->GetName().c_str(), aligned_max_size);
    }
  } else {
    uint32_t thread_dim = 0;
    (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kFFTSThreadDim, thread_dim);
    if (thread_dim > 0) {
      node_desc.thread_num_max = thread_dim;
    } else {
      node_desc.thread_num_max = 1;
    }
    node_desc.max_tiling_data = 0;
    node_desc.max_tail_tiling_data = 0;
    node_desc.workspace_cap = node->GetOpDesc()->GetWorkspaceBytes().size();
  }
  uint32_t need_mode_addr = 0U;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kNeedModeAddr, need_mode_addr);
  node_desc.addr_num = (need_mode_addr == 1U) ? 1U : 0U;
  node_desc.input_num = node->GetInDataNodesAndAnchors().size();
  node_desc.output_num = node->GetAllOutDataAnchorsSize();
  auto rt_arg = RtFFTSKernelLaunchArgs::Create(node, node_desc, total_size);
  FE_ASSERT_NOTNULL(rt_arg);
  GELOGD("Calculate %s AICore[%s]'s args size:%zu.", is_unknown ? "unknown" : "known", node->GetName().c_str(),
         total_size);
  pre_data_size = total_size;
  pre_data_ptr = std::move(rt_arg);
  return ge::GRAPH_SUCCESS;
}
FFTS_REGISTER_NODE_CALCULATER(ge::kEngineNameAiCore, CalcAICoreArgsMem);

/*
 * Get level 1 memory addr, set to FFTS+ to release after task launch
 * */
bool LoweringAICoreIfPostProc(const ge::NodePtr &node, std::vector<bg::DevMemValueHolderPtr> &output_addrs) {
  const auto *mem_pool_types = node->GetOpDesc()->GetExtAttr<std::vector<uint32_t>>(kFtfsMemoryPoolType);
  size_t out_size = output_addrs.size();
  if (mem_pool_types->size() != out_size) {
    GELOGE(ge::FAILED, "The number of node[%s] memory pool types[%zu] is not equal to the number of addresses[%zu].",
           node->GetNamePtr(), mem_pool_types->size(), out_size);
    return false;
  }
  std::vector<bg::ValueHolderPtr> alloc_holder_vec;
  for (size_t i = 0; i < out_size; ++i) {
    GELOGD("Node[%s]'s output[%zu] memory type is level[%u].", node->GetNamePtr(), i, (*mem_pool_types)[i] + 1);
    if ((*mem_pool_types)[i] == 0U) {
      alloc_holder_vec.emplace_back(output_addrs[i]);
    }
  }
  // make sure free after launch
  if (!node->GetOpDesc()->SetExtAttr(kFftsAllocVecHolder, std::move(alloc_holder_vec))) {
    return false;
  }
  return true;
}

ge::graphStatus UpdateRefOutputMemory(const FFTSLowerInput &lower_input,
                                      const std::map<size_t, size_t> &ref_map, const uint32_t &out_index,
                                      std::vector<std::vector<bg::DevMemValueHolderPtr>> &output_memory_addrs,
                                      std::vector<uint32_t> &mem_pool_types) {
  auto iter = ref_map.find(out_index);
  if (iter != ref_map.end()) {
    auto ref_input_index = iter->second;
    if (ref_input_index >= lower_input.mem_pool_types.size() || ref_input_index >= lower_input.input_addrs.size()) {
      GELOGE(ge::FAILED,
             "Output [%u] ref input [%zu], but input index over memory type size [%zu] or intput addr size [%zu].",
             out_index, ref_input_index, lower_input.mem_pool_types.size(), lower_input.input_addrs.size());
      return ge::GRAPH_FAILED;
    }

    auto mem_pool_type = lower_input.mem_pool_types[ref_input_index];
    output_memory_addrs[mem_pool_type].emplace_back(lower_input.input_addrs[ref_input_index]);
    mem_pool_types.emplace_back(mem_pool_type);
    GELOGD("Output index [%u] ref input index [%zu] don't need alloc memory.", out_index, ref_input_index);
    return ge::GRAPH_SUCCESS;
  }
  return ge::GRAPH_FAILED;
}

void ProcGELocalOutMem(const ge::NodePtr &node, size_t out_size, std::set<int32_t> &temp_outputs_index,
                       std::set<int32_t> **sub_graph_outputs_index) {
  bool ge_local_flag = false;
  for (const auto &peer_node_and_anchor : node->GetOutDataNodesAndAnchors()) {
    const auto &peer_node = peer_node_and_anchor.first;
    if (peer_node == nullptr) {
      continue;
    }
    if (peer_node->GetOpDesc()->GetOpEngineName() == "DNN_VM_GE_LOCAL") {
      GELOGD("Node[%s] peer out node[%s] is GELocal, force all outputs alloc by level 1 mem pool.",
             node->GetName().c_str(), peer_node->GetName().c_str());
      ge_local_flag = true;
      break;
    }
  }
  if (!ge_local_flag) {
    return;
  }
  for (uint32_t out_index = 0; out_index < out_size; ++out_index) {
    temp_outputs_index.insert(static_cast<int32_t>(out_index));
  }
  *sub_graph_outputs_index = &temp_outputs_index;
  return;
}

std::vector<bg::DevMemValueHolderPtr> AllocOutputMemorys(
    const ge::NodePtr &node, const FFTSLowerInput &lower_input, const std::vector<bg::ValueHolderPtr> output_sizes,
    const std::vector<bg::ValueHolderPtr> output_shapes,
    std::vector<std::vector<bg::DevMemValueHolderPtr>> &output_memory_addrs) {
  std::vector<bg::DevMemValueHolderPtr> output_addrs;
  std::vector<uint32_t> mem_pool_types;
  std::map<size_t, size_t> ref_map;
  if (bg::GetNodeRefMap(node, ref_map) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Node [%s] get ref fail.", node->GetName().c_str());
    return output_addrs;
  }
  auto *sub_graph_outputs_index = node->GetOpDesc()->GetExtAttr<std::set<int32_t>>(kFtfsSubGraphOutputsIndex);
  auto output_data_anchors_size = node->GetAllOutDataAnchorsSize();
  if (output_sizes.size() != output_shapes.size() || output_shapes.size() != output_data_anchors_size) {
    GELOGE(ge::FAILED, "Alloc node[%s] output memory fail, because outputsize [%zu] [%zu] and [%u] is not equal.",
           node->GetName().c_str(), output_sizes.size(), output_shapes.size(), output_data_anchors_size);
    return output_addrs;
  }

  std::set<int32_t> temp_outputs_index;
  ProcGELocalOutMem(node, output_data_anchors_size, temp_outputs_index, &sub_graph_outputs_index);
  if (sub_graph_outputs_index == nullptr || sub_graph_outputs_index->empty()) {
    GELOGD("Node [%s] all output allocate ffts memory.", node->GetName().c_str());
    for (uint32_t out_index = 0; out_index < output_data_anchors_size; out_index++) {
      if (UpdateRefOutputMemory(lower_input, ref_map, out_index,
                                output_memory_addrs, mem_pool_types) == ge::GRAPH_SUCCESS) {
        GELOGD("Node [%s] Output [%u] don't need alloc memory.", node->GetName().c_str(), out_index);

        auto mem_pool_type = *(mem_pool_types.rbegin());
        output_addrs.emplace_back(*(output_memory_addrs[mem_pool_type].rbegin()));
        continue;
      }

      auto addrs = bg::AllocateFftsMems(lower_input.ffts_mem_allocator, node->GetOpDesc()->GetStreamId(),
                                        {output_sizes[out_index]});
      if (addrs.empty() || addrs[0] == nullptr) {
        GELOGE(ge::FAILED, "Alloc node [%s] output index [%u] ffts memory fail.", node->GetName().c_str(), out_index);
        return {};
      }
      output_memory_addrs[1].emplace_back(addrs[0]);
      output_addrs.emplace_back(std::move(addrs[0]));
      mem_pool_types.emplace_back(1);
    }
    node->GetOpDesc()->SetExtAttr(kFtfsMemoryPoolType, mem_pool_types);
    return output_addrs;
  }

  // output with subgraph output
  for (uint32_t out_index = 0; out_index < output_data_anchors_size; out_index++) {
    if (UpdateRefOutputMemory(lower_input, ref_map, out_index,
                              output_memory_addrs, mem_pool_types) == ge::GRAPH_SUCCESS) {
      GELOGD("Node [%s] Output index [%u] don't need alloc memory.", node->GetName().c_str(), out_index);

      auto mem_pool_type = *(mem_pool_types.rbegin());
      output_addrs.emplace_back(*(output_memory_addrs[mem_pool_type].rbegin()));
      continue;
    }
    bg::DevMemValueHolderPtr output_addr;
    uint32_t mem_pool_type;
    if (sub_graph_outputs_index->find(out_index) == sub_graph_outputs_index->end()) {
      GELOGD("Node [%s] Output index [%u] alloc ffts memory.", node->GetName().c_str(), out_index);
      auto addrs = bg::AllocateFftsMems(lower_input.ffts_mem_allocator, node->GetOpDesc()->GetStreamId(),
                                        {output_sizes[out_index]});
      if (addrs.empty() || addrs[0] == nullptr) {
        GELOGE(ge::FAILED, "Alloc node [%s] output index [%u] ffts memory fail.", node->GetName().c_str(), out_index);
        return {};
      }
      output_addr = std::move(addrs[0]);
      mem_pool_type = 1;
    } else {
      auto output_size = bg::CalcOutTensorSize(node, static_cast<int32_t>(out_index), output_shapes[out_index]);
      if (output_size == nullptr) {
        GELOGE(ge::FAILED, "Node [%s] calc output index [%u] tensor size fail.", node->GetName().c_str(), out_index);
        return {};
      }
      output_addr = bg::AllocMem(kOnDeviceHbm, {output_size}, *(lower_input.global_data),
                                 node->GetOpDesc()->GetStreamId());
      if (output_addr == nullptr) {
        GELOGE(ge::FAILED, "Alloc node [%s] output index [%u] memory fail.", node->GetName().c_str(), out_index);
        return {};
      }
      mem_pool_type = 0;
    }
    output_memory_addrs[mem_pool_type].emplace_back(output_addr);
    output_addrs.emplace_back(std::move(output_addr));
    mem_pool_types.emplace_back(mem_pool_type);
  }
  node->GetOpDesc()->SetExtAttr(kFtfsMemoryPoolType, mem_pool_types);
  return output_addrs;
}

bg::ValueHolderPtr CalcFftsMemoryReuse(const ge::NodePtr &node,
                                       const std::vector<bg::DevMemValueHolderPtr> &output_ffts_memory_addrs,
                                       const bg::ValueHolderPtr &workspace_addrs) {
  auto *ffts_mem_alloc_vec_ptr = node->GetOpDesc()->GetExtAttr<HistoryMemInfoPtr>(kFftsMemAllocVecHolder);
  GELOGD("Node [%s] start calc ffts mem reuse.", node->GetName().c_str());
  if (ffts_mem_alloc_vec_ptr == nullptr || *ffts_mem_alloc_vec_ptr == nullptr) {
    GELOGI("Node [%s] don't need calc reuse ffts memory.", node->GetName().c_str());
    std::vector<int64_t> ctx_id_reuse_output;
    return bg::ValueHolder::CreateConst(&ctx_id_reuse_output, sizeof(ctx_id_reuse_output));
  }
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(workspace_addrs);

  auto out_ffts_mem_size = output_ffts_memory_addrs.size();
  auto out_ffts_mem_size_holder = bg::ValueHolder::CreateConst(&out_ffts_mem_size, sizeof(out_ffts_mem_size));
  inputs.emplace_back(out_ffts_mem_size_holder);
  // current node output use ffts memory pool
  inputs.insert(inputs.cend(), output_ffts_memory_addrs.cbegin(), output_ffts_memory_addrs.cend());

  size_t pos = inputs.size(); // rev pos too insert old output size
  inputs.emplace_back(nullptr); // rev pos too insert old output size

  HistoryMemInfoPtr history_mem_info_ptr = *ffts_mem_alloc_vec_ptr;
  size_t old_output_size = 0;
  // history node use ffts memory pool, set in funtion AddAllocFftsMemory
  for (auto &history_node_mem_info : *history_mem_info_ptr) { // every node
    inputs.insert(inputs.cend(), history_node_mem_info.cbegin(), history_node_mem_info.cend());
    old_output_size += history_node_mem_info.size(); // because addr and ctx one by one, so this size is double output
  }
  GELOGD("Node [%s] calc ffts mem reuse inputs on [%zu] insert size [%zu].",
         node->GetName().c_str(), pos, old_output_size);
  inputs[pos] = bg::ValueHolder::CreateConst(&old_output_size, sizeof(old_output_size));

  return bg::ValueHolder::CreateSingleDataOutput("FFTSCalculateFftsMemoryReuse", inputs);
}

ge::graphStatus AddOutputAddrWithCmoInvalidCtx(const std::vector<uint32_t> &mem_pool_types,
                                               const std::vector<bg::DevMemValueHolderPtr> &output_addrs,
                                               const std::vector<uint32_t> &ctx_id_vec,
                                               const std::vector<std::vector<int64_t>> &ctx_id_vv,
                                               HistoryNodeMemInfo &ffts_mem_invalid_ctx_id) {
  for (size_t out_index = 0; out_index < mem_pool_types.size(); out_index++) {
    // Alloc first memory pool
    if (mem_pool_types[out_index] == 0) {
      GELOGD("Output index [%zu] no ffts memroy pool.", out_index);
      continue;
    }
    auto iter = find(ctx_id_vec.begin(), ctx_id_vec.end(), out_index);
    // This output has no invalid cmo
    if (iter == ctx_id_vec.end()) {
      GELOGD("Output index [%zu] no cmo invalid.", out_index);
      continue;
    }

    size_t index = iter - ctx_id_vec.begin();
    if (index >= ctx_id_vv[0].size()) {
      GELOGI("Cmo ctx index [%zu] over size[%zu].", out_index, ctx_id_vv[0].size());
      continue;
    }

    std::vector<int64_t> ctx_id_by_output;
    for (auto &ctx_id_v : ctx_id_vv) {
      if (index >= ctx_id_v.size()) {
        GELOGI("Output index [%zu] in cmo invalid index [%zu] over size[%zu].", out_index, index, ctx_id_v.size());
        return ge::GRAPH_FAILED;
      }
      ctx_id_by_output.emplace_back(ctx_id_v[index]); // every thread in window for same output
    }
    auto ctx_vec_holder = bg::CreateContVecHolder(ctx_id_by_output);
    ffts_mem_invalid_ctx_id.emplace_back(output_addrs[out_index]);
    ffts_mem_invalid_ctx_id.emplace_back(ctx_vec_holder);
  }
  return ge::GRAPH_SUCCESS;
}

void AddAllocFftsMemory(const ge::NodePtr &node, const std::vector<bg::DevMemValueHolderPtr> &output_addrs) {
  std::vector<uint32_t> ctx_id_vec;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), CMO_IDX_KEY[1], ctx_id_vec);
  if (ctx_id_vec.empty()) {
    GELOGD("Node [%s] outputs has no invalid cmo.", node->GetName().c_str());
    return;
  }

  std::vector<std::vector<int64_t>> ctx_id_vv;
  (void)ge::AttrUtils::GetListListInt(node->GetOpDesc(), CMO_CTX_KEY[1], ctx_id_vv);
  if (ctx_id_vv.empty()) {
    GELOGD("Node [%s] has no invalid cmo id.", node->GetName().c_str());
    return;
  }

  const auto *mem_pool_types = node->GetOpDesc()->GetExtAttr<std::vector<uint32_t>>(kFtfsMemoryPoolType);
  if (mem_pool_types == nullptr) {
    GELOGD("Node [%s] mem pool type is null.", node->GetName().c_str());
    return;
  }
  if (mem_pool_types->size() != output_addrs.size()) {
    GELOGI("Node [%s] has invalid param [%zu] isn't same [%zu].",
           node->GetName().c_str(), mem_pool_types->size(), output_addrs.size());
    return;
  }

  HistoryNodeMemInfo ffts_mem_invalid_ctx_id;
  if (AddOutputAddrWithCmoInvalidCtx(*mem_pool_types, output_addrs, ctx_id_vec,
                                     ctx_id_vv, ffts_mem_invalid_ctx_id) != ge::GRAPH_SUCCESS) {
    return;
  }

  auto *ffts_mem_alloc_vec_ptr = node->GetOpDesc()->GetExtAttr<HistoryMemInfoPtr>(kFftsMemAllocVecHolder);
  if (ffts_mem_alloc_vec_ptr == nullptr || *ffts_mem_alloc_vec_ptr == nullptr) {
    HistoryMemInfoPtr history_mem_info_ptr = nullptr;
    GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), return);
    if (history_mem_info_ptr == nullptr) {
      GELOGE(ge::FAILED, "Make history ptr failed.");
      return;
    }
    history_mem_info_ptr->emplace_back(ffts_mem_invalid_ctx_id);
    node->GetOpDesc()->SetExtAttr(kFftsMemAllocVecHolder, history_mem_info_ptr);
  } else {
    (*ffts_mem_alloc_vec_ptr)->emplace_back(ffts_mem_invalid_ctx_id);
    node->GetOpDesc()->SetExtAttr(kFftsMemAllocVecHolder, *ffts_mem_alloc_vec_ptr);
  }
}

bg::ValueHolderPtr SinkBinForAicore(const ge::NodePtr &node, std::vector<bg::ValueHolderPtr> &tiling_ret) {
  auto core_type = ge::AttrUtils::GetStr(node->GetOpDesc(), ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE);
  FE_ASSERT_NOTNULL(core_type);
  GELOGD("Node[%s] core type[%s] to sink.", node->GetName().c_str(), core_type->c_str());
  if (*core_type == kCoreTypeAIC || *core_type == kCoreTypeAIV) {
    return SinkBinForFFTSAicore(node, tiling_ret);
  } else if (*core_type == kCoreTypeMixAIC || *core_type == kCoreTypeMixAIV) {
    return SinkBinForMixAiCore(node, tiling_ret);
  } else {
    GELOGE(ge::FAILED, "[SinkBinForAicore]Not support core type[%s] to sink.", core_type->c_str());
    return nullptr;
  }
}

bg::ValueHolderPtr SetNodeSkipCtx(const FFTSLowerInput &lower_input, std::vector<bg::ValueHolderPtr> &const_val) {
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.emplace_back(lower_input.skip_ctx_holder);
  inputs.insert(inputs.cend(), const_val.cbegin(),
                const_val.cbegin() + static_cast<uint32_t>(NodeConstVal::ORI_WINDOW_SIZE));
  return bg::ValueHolder::CreateVoid<bg::ValueHolder>("SetNodeSkipCtx", inputs);
}

bg::ValueHolderPtr UpdateAicoreDataDumpInfo(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
    const std::vector<bg::ValueHolderPtr> &thread_ret, const std::vector<bg::ValueHolderPtr> &args_inputs,
    const bg::ValueHolderPtr &thread_para, const std::vector<bg::DevMemValueHolderPtr> &output_addrs) {
  if (!IsDataDumpOpen()) {
    return nullptr;
  }

  std::vector<bg::ValueHolderPtr> inputs;
  // THREAD_DIM to get threadid
  inputs.emplace_back(lower_input.thread_dim);
  // AICORE_CTX
  std::vector<uint32_t> ctx_id_vec;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  auto ctx_holder = bg::CreateContVecHolder(ctx_id_vec);
  inputs.emplace_back(ctx_holder);
  // INPUT_SLICE_INDEXES
  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  auto in_idx_holder = bg::CreateContVecHolder(input_tensor_indexes);
  inputs.emplace_back(in_idx_holder);
  // OUTPUT_SLICE_INDEXES
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  auto out_idx_holder = bg::CreateContVecHolder(output_tensor_indexes);
  inputs.emplace_back(out_idx_holder);
  // FIRST_INPUT_SLICE_KEY~LAST_OUTPUT_SLICE_KEY
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::IN_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_IN_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::OUT_SHAPES)]);
  inputs.emplace_back(thread_ret[static_cast<size_t>(kernel::ThreadOutKey::LAST_OUT_SHAPES)]);
  // THREAD_PARA
  inputs.emplace_back(thread_para);
  // IN_MEM_TYPE
  inputs.emplace_back(args_inputs[static_cast<size_t>(kernel::ArgsInKey::IN_MEM_TYPE)]);
  // OUT_MEM_TYPE
  inputs.emplace_back(args_inputs[static_cast<size_t>(kernel::ArgsInKey::OUT_MEM_TYPE)]);
  // IO_START
  inputs.insert(inputs.cend(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  inputs.insert(inputs.cend(), output_addrs.cbegin(), output_addrs.cend());

  return bg::ValueHolder::CreateVoid<bg::ValueHolder>("AICoreUpdateDataDumpInfo", inputs);
}

bg::ValueHolderPtr UpdateAicoreExceptionDumpInfo(const FFTSLowerInput &lower_input,
                                                 const bg::ValueHolderPtr &workspace_addrs) {
  if (!IsExceptionDumpOpen()) {
    return nullptr;
  }
  std::vector<bg::ValueHolderPtr> inputs;
  // THREAD_DIM
  inputs.emplace_back(lower_input.thread_dim);
  // WORKSPACE
  inputs.emplace_back(workspace_addrs);
  // ARGS_PARA
  inputs.emplace_back(lower_input.args_para);
  return bg::ValueHolder::CreateVoid<bg::ValueHolder>("AICoreUpdateExceptionDumpInfo", inputs);
}

ge::graphStatus CollectNodeConstVal(const ge::NodePtr &node, std::vector<bg::ValueHolderPtr> &inputs) {
  uint32_t ctx_type = 0U;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kFFTSProfCtxType, ctx_type);
  auto type_holder = bg::ValueHolder::CreateConst(&ctx_type, sizeof(ctx_type));
  FE_ASSERT_NOTNULL(type_holder);
  inputs.emplace_back(type_holder);
  std::vector<uint32_t> ctx_id_vec;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  auto ctx_holder = bg::CreateContVecHolder(ctx_id_vec);
  inputs.emplace_back(ctx_holder);
  std::vector<uint32_t> atom_ctx_id_vec;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), kAtomicCtxIdList, atom_ctx_id_vec);
  ctx_holder = bg::CreateContVecHolder(atom_ctx_id_vec);
  inputs.emplace_back(ctx_holder);
  InsertCMOCtxList(node, inputs);
  // PREFETCH_TENSOR_KEY
  for (auto &key : CMO_IDX_KEY) {
    std::vector<int32_t> cmo_id_vec;
    (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), key, cmo_id_vec);
    auto ctx_vec_holder = bg::CreateContVecHolder(cmo_id_vec);
    inputs.emplace_back(ctx_vec_holder);
  }
  CHECK_HOLDERS_ALL_OK_RET(inputs, static_cast<uint32_t>(NodeConstVal::kNUM), return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

std::vector<bg::DevMemValueHolderPtr> LoweringFFTSDyNodeProc(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
    std::vector<bg::ValueHolderPtr>& output_shapes, bg::ValueHolderPtr &order_holder,
    std::vector<bg::ValueHolderPtr> &const_val) {
  GELOGD("Lowering ffts plus dynamic node[%s].", node->GetName().c_str());
  // . node thread
  std::vector<bg::ValueHolderPtr> thread_ret;
  (void)lower_input.ffts_thread_fun(node, lower_input.input_shapes, output_shapes, lower_input.thread_dim, thread_ret);
  CHECK_HOLDERS_ALL_OK_RET(thread_ret, static_cast<size_t>(kernel::ThreadOutKey::kNUM), return {});

  // . alloc tilingData + tailTilingData + host_args memory
  auto launch_arg = RedirectLaunchArgs(lower_input.args_para);
  CHECK_HOLDERS_ALL_OK_RET(launch_arg, static_cast<size_t>(AllocFFTSArgOutputs::kNum), return {});

  // . tail tiling + non tail tailing
  auto tiling_ret = FFTSTiling(node, lower_input, output_shapes, thread_ret, launch_arg);
  CHECK_HOLDERS_ALL_OK_RET(tiling_ret, (static_cast<size_t>(TilingContext::kOutputNum) << 1U) + 1U, return {});

  // . alloc workspace
  auto workspace_sizes = CalculateWorkSpaceAllocMemorySize(tiling_ret);
  auto workspace_addrs = bg::AllocateBatchFftsMems(lower_input.ffts_mem_allocator, workspace_sizes,
                                                   node->GetOpDesc()->GetStreamId());
  FE_ASSERT_NOTNULL(workspace_addrs);

  // . alloc output memory
  auto output_sizes = CalculateOutputsAllocMemorySize(node, thread_ret);
  std::vector<std::vector<bg::DevMemValueHolderPtr>> output_memory_addrs(kMaxMempoolTypeSize);
  auto output_addrs = AllocOutputMemorys(node, lower_input, output_sizes, output_shapes, output_memory_addrs);

  auto reuse_ret = CalcFftsMemoryReuse(node, output_memory_addrs[1], workspace_addrs);
  FE_ASSERT_NOTNULL(reuse_ret);

  // . sink bin for FFTS node
  auto sink_ret = SinkBinForAicore(node, tiling_ret);
  FE_ASSERT_NOTNULL(sink_ret);

  // . calculate thread offset
  auto thread_para = CalAutoThreadParam(node, lower_input, thread_ret, workspace_sizes, tiling_ret);
  FE_ASSERT_NOTNULL(thread_para);

  // . alloc && update args + H2D
  std::vector<bg::ValueHolderPtr> args_inputs;
  args_inputs.emplace_back(tiling_ret[(static_cast<size_t>(TilingContext::kOutputNum) << 1U)]);
  FE_ASSERT_TRUE(ConstructArgsInput(node, args_inputs, workspace_addrs, thread_para, lower_input));
  bg::ValueHolderPtr out_mem_type = args_inputs.back();
  auto args_ret = AICoreUpdateArgs(node, args_inputs, lower_input, output_addrs, sink_ret);
  FE_ASSERT_NOTNULL(args_ret);
  auto atomic_launch = LaunchFFTSAtomicClean(node, lower_input, {tiling_ret, workspace_addrs, output_sizes, thread_ret,
                                                                 output_addrs, out_mem_type, launch_arg, thread_para});
  // . update context
  auto update_ret = UpdateAicoreContext(const_val, lower_input, thread_ret, args_ret, reuse_ret);
  FE_ASSERT_NOTNULL(update_ret);
  if (atomic_launch != nullptr) {
    bg::ValueHolder::AddDependency(atomic_launch, update_ret);
  }

  // . data dump info
  auto data_dump_ret = UpdateAicoreDataDumpInfo(node, lower_input, thread_ret, args_inputs, thread_para, output_addrs);
  if (data_dump_ret != nullptr) {
    bg::ValueHolder::AddDependency(data_dump_ret, update_ret);
  }

  // . exception dump info
  auto exception_dump_ret = UpdateAicoreExceptionDumpInfo(lower_input, workspace_addrs);
  if (exception_dump_ret != nullptr) {
    bg::ValueHolder::AddDependency(exception_dump_ret, update_ret);
  }

  order_holder = update_ret;
  return output_addrs;
}

LowerResult LoweringFFTSAiCoreDyNode(const ge::NodePtr &node, const FFTSLowerInput &lower_input) {
  // . infer shape
  auto output_shapes = InferAiCoreStorageShape(node, lower_input.input_shapes, *(lower_input.global_data));
  FE_RET_ERR_RET_IF(output_shapes.empty(), "Infer shape failed.");
  std::vector<bg::ValueHolderPtr> const_val;
  FE_RET_ERR_RET_IF((CollectNodeConstVal(node, const_val) != ge::GRAPH_SUCCESS), "Collect const value failed.");
  if (!NeedCheckEmptyOutput(node)) {
    bg::ValueHolderPtr order_holder = nullptr;
    auto output_addrs = LoweringFFTSDyNodeProc(node, lower_input, output_shapes, order_holder, const_val);
    if (output_addrs.empty()) {
      return {HyperStatus::ErrorStatus(static_cast<const char*>("Lowering ffts aicore failed")), {}, {}, {}};
    }
    AddAllocFftsMemory(node, output_addrs);
    FE_RET_ERR_RET_IF((!LoweringAICoreIfPostProc(node, output_addrs)), "Lowering post-processing failed.");
    return {HyperStatus::Success(), {order_holder}, output_shapes, output_addrs};
  }
  // empty tensor proc
  bg::ValueHolderPtr cond = bg::ValueHolder::CreateSingleDataOutput("CheckOutputShapesEmpty", output_shapes);
  auto if_outputs = bg::If<bg::DevMemValueHolder>(cond,
     [&node, &output_shapes, &lower_input, &const_val]()->std::vector<bg::ValueHolderPtr> {
       auto output_sizes = bg::CalcTensorSize(node, output_shapes);
       std::vector<std::vector<bg::DevMemValueHolderPtr>> output_memory_addrs(kMaxMempoolTypeSize);
       auto output_addrs = AllocOutputMemorys(node, lower_input, output_sizes, output_shapes, output_memory_addrs);
       FE_ASSERT_NOTNULL(SetNodeSkipCtx(lower_input, const_val));
       std::vector<bg::ValueHolderPtr> ret(output_addrs.begin(), output_addrs.end());
       return ret;
     },
     [&node, &lower_input, &output_shapes, &const_val]()->std::vector<bg::ValueHolderPtr> {
       bg::ValueHolderPtr order_holder = nullptr;
       auto result = LoweringFFTSDyNodeProc(node, lower_input, output_shapes, order_holder, const_val);
       std::vector<bg::ValueHolderPtr> ret(result.begin(), result.end());
       return ret;
     },
     node->GetOpDesc()->GetStreamId());
  if (if_outputs.size() != output_shapes.size() || if_outputs.empty()) {
    return {HyperStatus::ErrorStatus(static_cast<const char*>("Lowering ffts dynamic aicore failed")), {}, {}, {}};
  }
  AddAllocFftsMemory(node, if_outputs);
  FE_RET_ERR_RET_IF((!LoweringAICoreIfPostProc(node, if_outputs)), "Conditional control op post-processing failed.");

  return {HyperStatus::Success(), {if_outputs[0]}, output_shapes, if_outputs};
}

LowerResult LoweringFFTSAiCoreNode(const ge::NodePtr &node, const FFTSLowerInput &lower_input) {
  bool is_unknown = false;
  (void)ge::AttrUtils::GetBool(node->GetOpDesc(), kUnknownShapeFromFe, is_unknown);
  if (is_unknown || bg::IsUnkownShape(node->GetOpDesc())) {
    auto ret = CheckFFTSLowerInput(lower_input);
    if (!ret.IsSuccess()) {
      REPORT_FE_ERROR("Dynamic node[%s]'s lower input is invalid.", node->GetName().c_str());
      GELOGE(ge::FAILED, "[LoweringFFTSAiCoreNode]Input is invalid.");
      return {ret, {}, {}, {}};
    }
    return LoweringFFTSAiCoreDyNode(node, lower_input);
  } else {
    auto ret = CheckFFTSStaLowerInput(lower_input);
    if (!ret.IsSuccess()) {
      REPORT_FE_ERROR("Static node[%s]'s lower input is invalid.", node->GetName().c_str());
      GELOGE(ge::FAILED, "[LoweringFFTSAiCoreNode]Input is invalid.");
      return {ret, {}, {}, {}};
    }
    return LoweringFFTSAiCoreStaNode(node, lower_input);
  }
}
FFTS_REGISTER_NODE_CONVERTER_PLACEMENT(ge::kFFTSAiCoreLowerFunc.c_str(), kOnDeviceHbm, LoweringFFTSAiCoreNode);
FFTS_REGISTER_NODE_CONVERTER_PLACEMENT(ge::kEngineNameAiCore.c_str(), kOnDeviceHbm, LoweringFFTSAiCoreNode);
}  // namespace gert

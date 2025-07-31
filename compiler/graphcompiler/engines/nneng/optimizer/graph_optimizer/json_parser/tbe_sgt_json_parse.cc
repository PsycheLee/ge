/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/json_parser/tbe_sgt_json_parse.h"
#include <fstream>
#include <memory>
#include "common/fe_log.h"
#include "common/fe_utils.h"
#include "common/util/json_util.h"
#include "graph/op_kernel_bin.h"

namespace fe {
namespace {
const uint32_t kTotalSgtJsonNum = 2;
const size_t kThreadNumMax = 2;
const std::string kStageParseTvmMgc = "[SubGraphOpt][ParseSgtJson][ParseTvmMgc]";
}

TbeSgtJsonFileParse::TbeSgtJsonFileParse(ge::Node& node) : node_(node), op_desc_(node.GetOpDesc()) {
  slice_info_ptr_ = op_desc_->TryGetExtAttr<ffts::ThreadSliceMapPtr>(ffts::kAttrSgtStructInfo, nullptr);
}

Status TbeSgtJsonFileParse::ParseTvmBlockDim() {
  std::vector<int32_t> block_dim_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    int32_t block_dim = 1;
    if (json_parser->ParseJsonAttr(false, kKeyBlockDim, block_dim, block_dim) == FAILED) {
      FE_LOGE("get attr block_dim for node[%s] failed.", op_desc_->GetName().c_str());
      return FAILED;
    }
    if (block_dim < -1 || block_dim > kMaxBlockDim) {
      FE_LOGE("blockDim[%d] is out of range, range is (-1, 65535).", block_dim);
      return FAILED;
    }

    if (block_dim == -1) {
      block_dim = 1;
    }
    block_dim_vec.emplace_back(block_dim);
    FE_LOGD("Op[%s] ParseSgtTvmBlockDim:[%d].", op_desc_->GetName().c_str(), block_dim);
  }
  (void)ge::AttrUtils::SetListInt(op_desc_, ge::TVM_ATTR_NAME_THREAD_BLOCKDIM, block_dim_vec);

  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseOpKBHitrate() {
  string graph_op_name;
  string session_graph_id;
  ge::ComputeGraphPtr graph = node_.GetOwnerComputeGraph();
  if (graph) {
    (void)ge::AttrUtils::GetStr(graph, ge::ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
    graph_op_name = session_graph_id;
    graph_op_name += "_";
    graph_op_name += op_desc_->GetName();
  } else {
    graph_op_name = op_desc_->GetName();
  }

  vector<std::string> kernel_name_vec;
  (void)ge::AttrUtils::GetListStr(op_desc_, GetAttrPrefix() + kThreadKernelName,
                                  kernel_name_vec);
  if (kernel_name_vec.size() != json_parse_impl_vec_.size()) {
      REPORT_FE_ERROR("Size of kernel_name_vec for node[%s] is invalid.", op_desc_->GetName().c_str());
      return FAILED;
  }

  size_t idx = 0UL;
  for (auto &json_parser : json_parse_impl_vec_) {
    bool kb_hit = false;
    if (json_parser->ParseJsonAttr(false, kKeyKBHit, kb_hit, kb_hit) == FAILED) {
      FE_LOGE("Failed to get attr op_hitrate for node [%s].", op_desc_->GetName().c_str());
      return FAILED;
    }
    // kb_hit log can not be deleted, other components are already in use.
    FE_LOGI("[op_kb_hit][%s][%d][%s]", graph_op_name.c_str(), kb_hit, kernel_name_vec[idx].c_str());
    ++idx;
  }
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseBatchBindOnly() {
  std::vector<bool> batch_bind_only_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    int32_t batch_bind_only = 0;
    if (json_parser->ParseJsonAttr(false, kKeyBatchBindOnly, batch_bind_only, batch_bind_only) == FAILED) {
      FE_LOGE("Failed to get attribute batch_bind_only for node [%s].", op_desc_->GetName().c_str());
      return FAILED;
    }

    batch_bind_only_vec.push_back(static_cast<bool>(batch_bind_only));
    FE_LOGD("Op[%s] Parse batch_bind_only[%d].", op_desc_->GetName().c_str(), batch_bind_only);
  }

  if (!ge::AttrUtils::SetListBool(op_desc_, ge::TVM_ATTR_NAME_THREAD_N_BATCH_SPLIT, batch_bind_only_vec)) {
    FE_LOGE("Setting attribute _is_n_batch_split for node[%s] failed.", op_desc_->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmMagic() {
  vector<std::string> magic_vec;
  vector<std::string> core_type;
  for (auto &json_parser : json_parse_impl_vec_) {
    std::string magic = "RT_DEV_BINARY_MAGIC_ELF";
    if (json_parser->ParseJsonAttr(true, kKeyMagic, magic, magic) == FAILED) {
      FE_LOGE("get attr magic for node[%s] failed.", op_desc_->GetName().c_str());
      return FAILED;
    }

    auto iter = std::find(kBinaryMagicTypesVec.begin(), kBinaryMagicTypesVec.end(), magic);
    if (iter == kBinaryMagicTypesVec.end()) {
      FE_LOGE("The magic value[%s] is not valid.", magic.c_str());
      FE_LOGE("%s Only support RT_DEV_BINARY_MAGIC_(ELF_AICPU/ELF/ELF_AIVEC/ELF_AICUBE/ELF_MIX_AIC/ELF_MIX_AIV).",
              kStageParseTvmMgc.c_str());
      return FAILED;
    }
    if (magic == "FFTS_BINARY_MAGIC_ELF_MIX_AIC") {
      core_type.emplace_back(kCoreTypeMixAIC);
    } else if (magic == "FFTS_BINARY_MAGIC_ELF_MIX_AIV") {
      core_type.emplace_back(kCoreTypeMixAIV);
    }
    magic_vec.emplace_back(magic);
    if (magic.compare("RT_DEV_BINARY_MAGIC_ELF") == 0 && IsEnhancedMixAiCore()) {
      attr_prefix_ = kTbeMixEnhancedPrefix;
      FE_LOGD("node: %s magic is %s set json parser prefix to %s and set attr mix_with_enhanced_kernel to true",
              op_desc_->GetName().c_str(), magic.c_str(), GetAttrPrefix().c_str());
      (void)ge::AttrUtils::SetBool(op_desc_, kMixEnhancedKernel, true);
    }
  }
  (void)ge::AttrUtils::SetListStr(op_desc_, ge::TVM_ATTR_NAME_THREAD_MAGIC, magic_vec);

  if (!core_type.empty()) {
    (void)ge::AttrUtils::SetListStr(op_desc_, ATTR_NAME_THREAD_CUBE_VECTOR_CORE_TYPE, core_type);
  }

  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmOldCoreType() {
  vector<std::string> core_type_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    std::string core_type;
    if (json_parser->ParseJsonAttr(false, kKeyOldCoreType, core_type, core_type) == FAILED) {
      FE_LOGE("Failed to get core type attribute for node [%s].", op_desc_->GetName().c_str());
      return FAILED;
    }

    if (core_type.empty()) {
      return SUCCESS;
    }
    FE_LOGD("Op[%s] Parse core type: %s.", op_desc_->GetName().c_str(), core_type.c_str());
    if ((core_type != "AIC" && core_type != "AIV")) {
      FE_LOGE("Data error! 'core_type' should be AIC or AIV.");
      return FAILED;
    }
    core_type_vec.emplace_back(core_type);
  }
  (void)ge::AttrUtils::SetListStr(op_desc_, ATTR_NAME_THREAD_CUBE_VECTOR_CORE_TYPE, core_type_vec);
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmCoreType() {
  vector<std::string> core_type_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    std::string core_type;
    if (json_parser->ParseJsonAttr(false, kKeyCoreType, core_type, core_type) == FAILED) {
      FE_LOGE("Failed to get core type attribute for node [%s].", op_desc_->GetName().c_str());
      return FAILED;
    }
    if (core_type.empty()) {
      continue;
    }
    FE_LOGD("Op[%s] Parse CoreType:%s.", op_desc_->GetName().c_str(), core_type.c_str());
    std::string attr_core_type;
    if (core_type == VECTOR_CORE_TYPE) {
      attr_core_type = kCoreTypeAIV;
    } else if (core_type == CUBE_CORE_TYPE || core_type == AI_CORE_TYPE) {
      attr_core_type = kCoreTypeAIC;
    }
    core_type_vec.emplace_back(attr_core_type);
  }
  if (!core_type_vec.empty()) {
    (void)ge::AttrUtils::SetListStr(op_desc_, ATTR_NAME_THREAD_CUBE_VECTOR_CORE_TYPE, core_type_vec);
  }

  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmStrTaskRatio() {
  vector<int32_t> task_ratios;
  vector<std::string> core_types;
  for (auto &json_parser : json_parse_impl_vec_) {
    int32_t cube_ratio = 0;
    int32_t vector_ratio = 0;
    bool dyn_ratio = false;
    if (json_parser->ParseTvmTaskRatio(cube_ratio, vector_ratio, dyn_ratio) == FAILED) {
      REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmTaskRatio] Failed to get task_ratio for node [%s].",
                      op_desc_->GetName().c_str());
      return FAILED;
    }
    FE_LOGD("Op[%s] Parse task_ratio[%d:%d].", op_desc_->GetName().c_str(), cube_ratio, vector_ratio);

    int32_t task_ratio = 0;
    if (cube_ratio == 0) {
      core_types.emplace_back(kCoreTypeMixAIV);
    } else if (vector_ratio == 0) {
      core_types.emplace_back(kCoreTypeMixAIC);
    } else if (cube_ratio > vector_ratio) {
      task_ratio = static_cast<int32_t>(cube_ratio / vector_ratio);
      core_types.emplace_back(kCoreTypeMixAIV);
    } else {
      task_ratio = static_cast<int32_t>(vector_ratio / cube_ratio);
      core_types.emplace_back(kCoreTypeMixAIC);
    }
    task_ratios.emplace_back(task_ratio);
  }
  std::vector<std::string> kernel_prefix_list;
  if (core_type_ == kCoreTypeMixEnhance) {
    kernel_prefix_list.emplace_back(kTbeMixEnhancedPrefix);
  } else {
    kernel_prefix_list.emplace_back(kTbeMixCubePrefix);
    kernel_prefix_list.emplace_back(kTbeMixVectorPrefix);
  }
  (void)ge::AttrUtils::SetListInt(op_desc_, kThreadTaskRadio, task_ratios);
  (void)ge::AttrUtils::SetListStr(op_desc_, ATTR_NAME_THREAD_CUBE_VECTOR_CORE_TYPE, core_types);
  (void)ge::AttrUtils::SetListStr(op_desc_, kKernelNamesPrefix, kernel_prefix_list);
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmTaskRatio() {
  if (IsEnhancedMixAiCore() || IsDynamicTaskRatio()) {
    return ParseTvmStrTaskRatio();
  }
  vector<uint32_t> task_ratios;
  for (auto &json_parser : json_parse_impl_vec_) {
    uint32_t task_ratio = 0;
    if (json_parser->ParseJsonAttr(false, kKeyTaskRation, task_ratio, task_ratio) == FAILED) {
      REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmTaskRatio] Failed to get task_ratio for node [%s].",
                      op_desc_->GetName().c_str());
      return FAILED;
    }
    if (task_ratio == 0) {
      FE_LOGD("Task ratio for Node [%s] is empty.", op_desc_->GetName().c_str());
      return SUCCESS;
    }
    FE_LOGD("Parse task_ratio[%u] from node %s.", task_ratio, op_desc_->GetName().c_str());
    task_ratios.push_back(task_ratio);
  }
  if (!ge::AttrUtils::SetListInt(op_desc_, kThreadTaskRadio, task_ratios)) {
    REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmTaskRatio] Failed to set task_ratio attribute for node [%s].",
                    op_desc_->GetName().c_str());
    return FAILED;
  }
  vector<std::string> kernel_prefix_list;
  kernel_prefix_list.emplace_back(kTbeMixCubePrefix);
  kernel_prefix_list.emplace_back(kTbeMixVectorPrefix);
  (void)ge::AttrUtils::SetListStr(op_desc_, kKernelNamesPrefix, kernel_prefix_list);
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmModeInArgsFirstField() {
  std::vector<bool> mode_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    uint32_t mode = 0;
    if (json_parser->ParseJsonAttr(false, kKeyModeInArgsFirstField, mode, mode) == FAILED) {
      FE_LOGE("Failed to get attribute modeInArgsFirstField for node [%s].", op_desc_->GetName().c_str());
      return FAILED;
    }

    mode_vec.push_back(static_cast<bool>(mode));
    FE_LOGD("Op[%s] Parse modeInArgsFirstField: %u.", op_desc_->GetName().c_str(), mode);
  }

  if (!ge::AttrUtils::SetListBool(op_desc_, kThreadModeInArgsFirstField, mode_vec)) {
    FE_LOGE("Setting attribute modeInArgsFirstField for node [%s] failed.", op_desc_->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmInterCoreSync() {
  std::vector<bool> inter_core_sync_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    uint32_t inter_core_sync = 0;
    if (json_parser->ParseJsonAttr(false, kKeyIntercoreSync, inter_core_sync, inter_core_sync) == FAILED) {
      FE_LOGE("Failed to get attr IntercoreSync for node [%s]", op_desc_->GetName().c_str());
      return FAILED;
    }
    FE_LOGD("Op[%s], Parse IntercoreSync[%u].", op_desc_->GetName().c_str(), inter_core_sync);
    inter_core_sync_vec.emplace_back(static_cast<bool>(inter_core_sync));
  }
  if (!ge::AttrUtils::SetListBool(op_desc_, kThreadIntercoreSync, inter_core_sync_vec)) {
    FE_LOGE("Setting IntercoreSync attribute for node [%s] failed.", op_desc_->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmWorkSpace() {
  /* The following vector contains non-tail and tail workspace information. */
  std::vector<std::vector<int64_t>> tvm_workspace_types_vec;
  std::vector<std::vector<int64_t>> tvm_workspace_sizes_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    std::vector<int64_t> tvm_workspace_types;
    std::vector<int64_t> tvm_workspace_sizes;
    if (json_parser->ParseTvmWorkSpace(tvm_workspace_sizes, tvm_workspace_types) == FAILED) {
      FE_LOGE("get attr workspace for node[%s] failed.", op_desc_->GetName().c_str());
      return FAILED;
    }
    bool is_type_and_size_empty = tvm_workspace_types.empty() && tvm_workspace_sizes.empty();
    if (is_type_and_size_empty) {
      return SUCCESS;
    }

    tvm_workspace_sizes_vec.emplace_back(tvm_workspace_sizes);
    tvm_workspace_types_vec.emplace_back(tvm_workspace_types);
  }

  uint32_t thread_num = slice_info_ptr_->slice_instance_num;
  /* The size of one non-tail workspace.
   * Attention!! This variable is not the total number of all non-tail workspaces. */
  size_t non_tail_workspace_size = 0;
  bool branch1 = (thread_num == 1 && tvm_workspace_sizes_vec.size() == 1);
  bool branch2 = (thread_num >= kTotalSgtJsonNum && tvm_workspace_types_vec.size() == kTotalSgtJsonNum);
  if (thread_num == 0) {
    FE_LOGE("[SubGraphOpt][Compile][ParseSgtWorkSpace] Thread number for node %s of type %s is zero.",
            op_desc_->GetName().c_str(), op_desc_->GetType().c_str());
    return FAILED;
  } else if (branch1) {
    non_tail_workspace_size =  tvm_workspace_sizes_vec[0].size();
  } else if (branch2) {
    /* We combine all non-tail threads' workspace size together and
     * then pad the tail thread's workspace at the end of this vector. */
    non_tail_workspace_size = tvm_workspace_sizes_vec[0].size();
    if (non_tail_workspace_size != tvm_workspace_sizes_vec[1].size() ||
        non_tail_workspace_size != tvm_workspace_types_vec[0].size() ||
        tvm_workspace_types_vec[0].size() != tvm_workspace_types_vec[1].size()) {
      FE_LOGE("[SubGraphOpt][Compile][ParseSgtWorkSpace][Node %s, type %s]Thread num %u,"
              " workspace_sizes.size[%zu] is not equal to workspace_types.size [%zu]",
              op_desc_->GetName().c_str(), op_desc_->GetType().c_str(), thread_num,
              tvm_workspace_types_vec[0].size(), tvm_workspace_types_vec[1].size());
      return FAILED;
    }
    // get max between tail workspace size and no tail workspace size
    for (size_t i = 0; i < non_tail_workspace_size; i++) {
      if (tvm_workspace_types_vec[0][i] != tvm_workspace_types_vec[1][i]) {
        FE_LOGE("[SubGraphOpt][Compile][ParseSgtWorkSpace][Node %s, type %s] workspace type no tail [%ld] and "
                "tail [%ld] differ.", op_desc_->GetName().c_str(), op_desc_->GetType().c_str(),
                tvm_workspace_types_vec[0][i], tvm_workspace_types_vec[1][i]);
        return FAILED;
      }
      tvm_workspace_sizes_vec[0][i] = std::max(tvm_workspace_sizes_vec[0][i], tvm_workspace_sizes_vec[1][i]);
    }
  } else {
    FE_LOGE("[SubGraphOpt][Compile][ParseSgtWorkSpace][Node %s, type %s]Thread num %u or "
            "workspace num [%zu, %zu] are invalid.",
            op_desc_->GetName().c_str(), op_desc_->GetType().c_str(),
            thread_num, tvm_workspace_sizes_vec.size(), tvm_workspace_types_vec.size());
    return FAILED;
  }
  bool is_type_or_size_empty = tvm_workspace_sizes_vec.empty() || tvm_workspace_types_vec.empty();
  if (is_type_or_size_empty) {
    return FAILED;
  }
  op_desc_->SetWorkspaceBytes(tvm_workspace_sizes_vec[0]);
  (void)ge::AttrUtils::SetInt(op_desc_, NON_TAIL_WORKSPACE_SIZE, non_tail_workspace_size);
  if (!tvm_workspace_types_vec[0].empty()) {
    ge::AttrUtils::SetListInt(op_desc_, ge::TVM_ATTR_NAME_WORKSPACE_TYPE, tvm_workspace_types_vec[0]);
  }
  return SUCCESS;
}

void TbeSgtJsonFileParse::GetWorkspaceAtomicFlagAndOutputIndexFlag(const std::vector<int64_t> &parameters_index,
                                                                   const size_t &workspace_num,
                                                                   const size_t &input_num, const size_t &output_num,
                                                                   std::vector<int64_t> &output_index,
                                                                   int64_t &workspace_atomic_flag,
                                                                   bool &output_index_flag) const {
  size_t parameters_index_size = parameters_index.size();
  for (size_t i = 0; i < workspace_num; ++i) {
    size_t index = input_num + output_num + i;
    if (index >= parameters_index_size) {
      continue;
    }
    if (parameters_index[index] == 1) {
      workspace_atomic_flag = 1;
      break;
    }
  }
  for (size_t i = 0; i < output_num; ++i) {
    size_t index = input_num + i;
    if (index >= parameters_index_size) {
      continue;
    }
    output_index.push_back(parameters_index[index]);
    if (parameters_index[index] != 0) {
      output_index_flag = true;
    }
  }
}

Status TbeSgtJsonFileParse::SetAtomicInfo(std::vector<int64_t> &parameters_index,
                                          std::vector<int64_t> &ub_atomic_params,
                                          int64_t &workspace_atomic_flag,
                                          std::vector<int64_t> &output_index) {
  std::vector<int64_t> cur_output_index;
  size_t input_num = op_desc_->GetInputsSize();
  size_t workspace_num = op_desc_->GetWorkspaceBytes().size();
  size_t output_num = op_desc_->GetOutputsSize();
  size_t total_size = input_num + workspace_num + output_num;
  bool is_support_unknown_shape = false;
  if (ge::AttrUtils::GetBool(op_desc_, ATTR_NAME_SUPPORT_DYNAMIC_SHAPE, is_support_unknown_shape) &&
      is_support_unknown_shape) {
    total_size = input_num + workspace_num + output_num + 1;
  }
  if (total_size >= parameters_index.size()) {
    size_t loss_num = total_size - parameters_index.size();
    for (size_t i = 0; i < loss_num; ++i) {
      parameters_index.push_back(0);
    }
    ub_atomic_params = parameters_index;
  } else {
    FE_LOGD("The parameters size exceeds the combined size of input, workspace, and output.");
    FE_LOGD("inputNum:%zu, output_num:%zu, workspaceSize:%zu, para_size:%zu name:%s", input_num, output_num,
            workspace_num, parameters_index.size(), op_desc_->GetName().c_str());
    ub_atomic_params = parameters_index;
    return SUCCESS;
  }
  // in parameters data sort as input->workspace->output
  bool output_index_flag = false;
  GetWorkspaceAtomicFlagAndOutputIndexFlag(parameters_index, workspace_num, input_num, output_num,
                                           cur_output_index, workspace_atomic_flag, output_index_flag);

  if (output_index_flag) {
    output_index = cur_output_index;
  }
  return SUCCESS;
}

void TbeSgtJsonFileParse::SetAtomicInitInfo(std::vector<std::vector<int64_t>> &ub_atomic_params_vec,
                                            std::vector<std::vector<int64_t>> &atomic_ouput_index_vec,
                                            std::vector<int64_t> &atomic_workspace_flag_vec,
                                            std::vector<AtomicInitInfo> &atomic_init_info_vec)
{
  (void)ge::AttrUtils::SetListListInt(op_desc_, "thread_ub_atomic_params", ub_atomic_params_vec);
  if (!atomic_workspace_flag_vec.empty()) {
    (void)ge::AttrUtils::SetListInt(op_desc_, TBE_OP_THREAD_ATOMIC_WORKSPACE_FLAG, atomic_workspace_flag_vec);
  }
  if (!atomic_ouput_index_vec.empty()) {
    (void)ge::AttrUtils::SetListListInt(op_desc_, TBE_OP_THREAD_ATOMIC_OUTPUT_INDEX, atomic_ouput_index_vec);
  }

  std::vector<std::vector<int64_t>> dtype_int_list_vec;
  std::vector<std::vector<int64_t>> init_value_int64_list_vec;
  std::vector<std::vector<float>> init_value_float_list_vec;
  for (auto atomic_init_info : atomic_init_info_vec) {
    if (!atomic_init_info.dtype_list.empty()) {
      std::vector<int64_t> dtype_int_list;
      for (auto dtype : atomic_init_info.dtype_list) {
        int64_t dtype_enum_to_int = dtype;
        dtype_int_list.push_back(dtype_enum_to_int);
      }
        dtype_int_list_vec.push_back(dtype_int_list);
    }
    if (!atomic_init_info.init_value_int64_list.empty()) {
      init_value_int64_list_vec.push_back(atomic_init_info.init_value_int64_list);
    }
    if (!atomic_init_info.init_value_float_list.empty()) {
      init_value_float_list_vec.push_back(atomic_init_info.init_value_float_list);
    }
  }
  if (!dtype_int_list_vec.empty()) {
    (void)ge::AttrUtils::SetListListInt(op_desc_, TBE_OP_THREAD_ATOMIC_DTYPES, dtype_int_list_vec);
  }
  if (!init_value_int64_list_vec.empty()) {
    (void)ge::AttrUtils::SetListListInt(op_desc_, TBE_OP_THREAD_ATOMIC_INT64_VALUES, init_value_int64_list_vec);
  }
  if (!init_value_float_list_vec.empty()) {
    (void)ge::AttrUtils::SetListListFloat(op_desc_, TBE_OP_THREAD_ATOMIC_FLOAT_VALUES, init_value_float_list_vec);
  }
  return;
}

Status TbeSgtJsonFileParse::ParseTvmParameters() {
  std::vector<std::vector<int64_t>> atomic_ouput_index_vec;
  std::vector<std::vector<int64_t>> ub_atomic_params_vec;
  std::vector<int64_t> atomic_workspace_flag_vec;
  std::vector<AtomicInitInfo> atomic_init_info_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    std::vector<int64_t> parameters_index;
    std::vector<int64_t> ub_atomic_params;
    int64_t workspace_atomic_flag = -1;
    std::vector<int64_t> output_index;
    AtomicInitInfo atomic_init_info;

    if (json_parser->ParseTvmParameters(parameters_index, atomic_init_info) == FAILED) {
    FE_LOGE("Failed to get attribute parameters for node [%s].", op_desc_->GetName().c_str());
    return FAILED;
    }

    atomic_init_info_vec.push_back(atomic_init_info);

    if (parameters_index.empty()) {
      return SUCCESS;
    }
    if (SetAtomicInfo(parameters_index, ub_atomic_params, workspace_atomic_flag, output_index) != SUCCESS) {
      FE_LOGE("Failed to set atomic info for node [%s].", op_desc_->GetName().c_str());
      return FAILED;
    }

    ub_atomic_params_vec.push_back(ub_atomic_params);
    if (workspace_atomic_flag != -1) {
      atomic_workspace_flag_vec.push_back(workspace_atomic_flag);
    }
    if (!output_index.empty()) {
      atomic_ouput_index_vec.push_back(output_index);
    }
  }

  SetAtomicInitInfo(ub_atomic_params_vec, atomic_ouput_index_vec, atomic_workspace_flag_vec, atomic_init_info_vec);
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmWspMode() {
  std::vector<std::string> wsp_mode_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    bool wsp_mode = false;
    if (json_parser->ParseJsonAttr(false, kKeyWspMode, wsp_mode, wsp_mode) == FAILED) {
      FE_LOGE("Failed to get wspMode attribute for node [%s].", op_desc_->GetName().c_str());
      return FAILED;
    }

    const string folded_mode = "folded";
    const string unfolded_mode = "unfolded";
    wsp_mode_vec.push_back(wsp_mode ? folded_mode : unfolded_mode);
  }
  (void)ge::AttrUtils::SetListStr(op_desc_, TBE_OP_THREAD_ATOMIC_WSP_MODE, wsp_mode_vec);
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmMetaData() {
  // master json donot have binFileSuffix binFileName sha256
  std::vector<std::string> meta_data_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    string meta_data;
    if (json_parser->ParseTvmMetaData(meta_data) == FAILED) {
      FE_LOGE("get attr metadata for node[%s] failed.", op_desc_->GetName().c_str());
      return FAILED;
    }

    meta_data_vec.push_back(meta_data);
  }
  (void)ge::AttrUtils::SetListStr(op_desc_,
                                  GetAttrPrefix() + ge::TVM_ATTR_NAME_THREAD_METADATA,
                                  meta_data_vec);
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseTvmKernelName() {
  std::vector<std::string> kernel_name_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    std::string kernel_name;
    if (json_parser->ParseJsonAttr(false, kKeyKernelName, kernel_name, kernel_name) == FAILED) {
      REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmKernelName] get attr kernel name for node[%s] "
                      "failed.", op_desc_->GetName().c_str());
      return FAILED;
    }
    kernel_name_vec.push_back(kernel_name);
  }
  (void)ge::AttrUtils::SetListStr(op_desc_, GetAttrPrefix() + kThreadKernelName, kernel_name_vec);
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseGlobleWorkspaceStatus() {
  ge::ComputeGraphPtr graph = node_.GetOwnerComputeGraph();
  if (graph == nullptr) {
    REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseGlobleWorkspaceStatus] get graph for node[%s] failed.",
                    op_desc_->GetName().c_str());
    return FAILED;
  }
  FE_LOGD("[SubGraphOpt][ParseSgtJson][ParseGlobleWorkspaceStatus] get graph[%s] successfully for node[%s].",
          graph->GetName().c_str(), node_.GetName().c_str());

  for (auto &json_parser : json_parse_impl_vec_) {
    KeyGlobalWorkspaceSpecWorkspace global_work_space = {0, 0};
    Status ret = json_parser->ParseGlobleWorkspaceStatus(global_work_space);
    if (ret == FAILED) {
      REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseGlobleWorkspaceStatus] "
                      "get globleworkspace_status for node[%s] failed.", op_desc_->GetName().c_str());
      return FAILED;
    }
    if (ret == NOT_CHANGED) {
      continue;
    }
    if (!ge::AttrUtils::HasAttr(graph, kGlobalworkspaceBytes)) {
      (void)ge::AttrUtils::SetInt(graph, kGlobalworkspaceBytes, global_work_space.size);
      FE_LOGD("[SubGraphOpt][Compile][ParseGlobalWorkspaceStatus] graph[%s] op[%s] set [%s:%ld] success",
              graph->GetName().c_str(), op_desc_->GetName().c_str(),
              kGlobalworkspaceBytes.c_str(), global_work_space.size);
    }
    if (!ge::AttrUtils::HasAttr(graph, kKeyGlobalWorkspace)) {
      (void)ge::AttrUtils::SetInt(graph, kKeyGlobalWorkspace, 0);
    }
    (void)ge::AttrUtils::SetStr(op_desc_, kGlobalWorkspaceRef, kKeyGlobalWorkspace);
    (void)ge::AttrUtils::SetInt(op_desc_, kGlobalworkspaceType, global_work_space.type);
    (void)ge::AttrUtils::SetInt(op_desc_, kGlobalworkspaceSize, global_work_space.size);
    FE_LOGD("[SubGraphOpt][Compile][ParseGlobalWorkspaceStatus] Set attr globalworkspace_type[%ld], "
            "globalworkspace_size[%ld] for op[%s].", global_work_space.type, global_work_space.size,
            op_desc_->GetName().c_str());
  }
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseConvCompressParameters() {
  std::vector<std::vector<int64_t>> compress_params_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    std::vector<int64_t> compress_params;
    if (json_parser->ParseJsonAttr(false, kKeyCompressParameters, compress_params, compress_params) == FAILED) {
      REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmKernelName] get attr compress parameters "
                      "for node[%s] failed.", op_desc_->GetName().c_str());
      return FAILED;
    }

    if (compress_params.empty()) {
      return SUCCESS;
    }
    compress_params_vec.push_back(compress_params);
  }
  if (!ge::AttrUtils::SetListListInt(op_desc_, ATTR_NAME_THREAD_COMPRESS_PARAMETERS, compress_params_vec)) {
    REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmKernelName] Failed to set attr compress_weight "
                    "for node[%s].", op_desc_->GetName().c_str());
    return FAILED;
  }

  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseWeightRepeat() {
  std::vector<int64_t> weight_repeat_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    int64_t weight_repeat = INT64_MAX;
    if (json_parser->ParseJsonAttr(false, kKeyWeightRepeat, weight_repeat, weight_repeat) == FAILED) {
      REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmKernelName] get attr weight repeat "
                      "for node[%s] failed.", op_desc_->GetName().c_str());
      return FAILED;
    }

    if (weight_repeat == INT64_MAX) {
      return SUCCESS;
    }

    weight_repeat_vec.push_back(weight_repeat);
    FE_LOGI("The weight repeat of node [%s] is %ld times.", op_desc_->GetName().c_str(), weight_repeat);
  }

  if (!ge::AttrUtils::SetListInt(op_desc_, ATTR_NAME_THREAD_WEIGHT_REPEAT, weight_repeat_vec)) {
    REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmKernelName] Failed to set attr weight_repeat "
                    "for node[%s].", op_desc_->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseOpParaSize() {
  std::vector<int64_t> op_para_size_vec;
  for (auto &json_parser : json_parse_impl_vec_) {
    int64_t op_para_size = 0;
    if (json_parser->ParseJsonAttr(false, kKeyOpParaSize, op_para_size, op_para_size) == FAILED) {
      REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][ParseTvmKernelName] get attr op para size "
                      "for node[%s] failed.", op_desc_->GetName().c_str());
      return FAILED;
    }
    FE_LOGD("Op[%s] ParseOpParaSize: [%ld].", op_desc_->GetName().c_str(), op_para_size);
  }
  (void)ge::AttrUtils::SetListInt(op_desc_, OP_THREAD_PARA_SIZE, op_para_size_vec);

  return SUCCESS;
}

Status TbeSgtJsonFileParse::PackageTvmBinFile() {
  std::vector<ge::OpKernelBinPtr> kernel_bin_ptr_vec;
  std::vector<std::string> tbe_kernel_name_vec;
  std::vector<ge::Buffer> buffer_vec;
  std::vector<int32_t> tbe_kernel_size;

  for (size_t i = 0; i < json_parse_impl_vec_.size(); ++i) {
    ge::OpKernelBinPtr tbe_kernel_ptr = json_parse_impl_vec_[i]->GetOpKernelBinPtr();
    if (tbe_kernel_ptr == nullptr) {
      vector<char> buffer;
      if (json_parse_impl_vec_[i]->PackageTvmBinFile(buffer) == FAILED) {
        REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][PackageTvmBinFile] get attr bin file for node[%s] failed.",
                        op_desc_->GetName().c_str());
        return FAILED;
      }
      vector<std::string> kernel_name_vec;
      (void)ge::AttrUtils::GetListStr(op_desc_, GetAttrPrefix() + kThreadKernelName,
                                      kernel_name_vec);
      if (kernel_name_vec.size() <= i) {
        REPORT_FE_ERROR("[SubGraphOpt][ParseSgtJson][PackageTvmBinFile] the index %zu is out of bounds for the array with size %zu.",
                        i, kernel_name_vec.size());
        return FAILED;
      }
      FE_MAKE_SHARED(tbe_kernel_ptr = std::make_shared<ge::OpKernelBin>(kernel_name_vec[i], std::move(buffer)),
                     return FAILED);
    }

    kernel_bin_ptr_vec.push_back(tbe_kernel_ptr);
    tbe_kernel_name_vec.push_back(tbe_kernel_ptr->GetName());

    ge::Buffer tbe_kernel_buffer(tbe_kernel_ptr->GetBinDataSize());
    tbe_kernel_buffer = ge::Buffer::CopyFrom(tbe_kernel_ptr->GetBinData(), tbe_kernel_ptr->GetBinDataSize());
    buffer_vec.push_back(tbe_kernel_buffer);
    tbe_kernel_size.push_back(static_cast<int32_t>(tbe_kernel_ptr->GetBinDataSize()));
    (void)op_desc_->SetExtAttr(ge::ATTR_NAME_OP_FILE_PATH, json_parse_impl_vec_[i]->GetTvmDirPath());
  }

  (void)op_desc_->SetExtAttr(GetAttrPrefix() + ge::OP_EXTATTR_NAME_THREAD_TBE_KERNEL,
                             kernel_bin_ptr_vec);
  (void)ge::AttrUtils::SetListStr(op_desc_, GetAttrPrefix() + ge::ATTR_NAME_THREAD_TBE_KERNEL_NAME,
                                  tbe_kernel_name_vec);
  (void)ge::AttrUtils::SetListBytes(op_desc_, GetAttrPrefix() + ge::ATTR_NAME_THREAD_TBE_KERNEL_BUFFER,
                                    buffer_vec);
  (void)ge::AttrUtils::SetListInt(op_desc_, GetAttrPrefix() + ATTR_NAME_THREAD_TBE_KERNEL_SIZE,
                                  tbe_kernel_size);
  return SUCCESS;
}

Status TbeSgtJsonFileParse::ParseScheduleMode() {
  for (const auto &json_parser : json_parse_impl_vec_) {
    int64_t schedule_mode = 0;
    (void)json_parser->ParseJsonAttr(false, kKeyScheduleMode, static_cast<int64_t>(0), schedule_mode);
    if (schedule_mode < 0 || schedule_mode > UINT32_MAX) {
      REPORT_FE_ERROR("Schedule mode [%ld] from op [%s, %s]'s JSON is invalid.",
                      schedule_mode, op_desc_->GetNamePtr(), op_desc_->GetTypePtr());
      return FAILED;
    }
    if (schedule_mode > 0) {
      (void) ge::AttrUtils::SetInt(op_desc_, kAttrScheduleMode, schedule_mode);
      FE_LOGD("Setting schedule mode attribute [%ld] for operation [%s, %s].",
              schedule_mode, op_desc_->GetNamePtr(), op_desc_->GetTypePtr());
    }
  }
  return SUCCESS;
}

bool TbeSgtJsonFileParse::IsEnhancedMixAiCore() {
  if (!core_type_.empty()) {
    return core_type_ == kCoreTypeMixEnhance;
  }
  (void)json_parse_impl_vec_[0]->ParseJsonAttr(false, kKeyCoreType, core_type_, core_type_);
  FE_LOGD("Op[%s] Get Core Type: %s.", op_desc_->GetName().c_str(), core_type_.c_str());
  return core_type_ == kCoreTypeMixEnhance ;
}

bool TbeSgtJsonFileParse::IsDynamicTaskRatio() const{
  std::string task_ratio;
  (void)json_parse_impl_vec_[0]->ParseJsonAttr(false, kKeyTaskRation, task_ratio, task_ratio);
  FE_LOGD("Op[%s] Get task_ration: %s.", op_desc_->GetName().c_str(), task_ratio.c_str());
  return task_ratio == kDynRatioTilingKey;
}

Status TbeSgtJsonFileParse::PackageTvmJsonInfo(const std::vector<CompileResultInfo> &compile_results) {
  if (compile_results.size() < kThreadNumMax) {
    FE_LOGE("[SubGraphOpt][ParseJson][PkgTvmJsInfo] json file path size[%zu] invalid", compile_results.size());
    return FAILED;
  }
  json_parse_impl_vec_.resize(compile_results.size());
  for (size_t i = 0; i < compile_results.size(); ++i) {
    json_parse_impl_vec_[i] = std::unique_ptr<TbeJsonFileParseImpl>(new (std::nothrow) TbeJsonFileParseImpl());
    FE_CHECK_NOTNULL(json_parse_impl_vec_[i]);
    Status ret = json_parse_impl_vec_[i]->Initialize(compile_results.at(i).json_file_path,
                                                     compile_results.at(i).json_ptr, compile_results.at(i).bin_ptr);
    if (ret != SUCCESS) {
      return FAILED;
    }
  }

  for (auto &parseFunc : parse_func_map_) {
    if ((this->*(parseFunc.second))() != SUCCESS) {
      FE_LOGE("Parsing failed, the JSON file: %s.", parseFunc.first.c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

const std::string& TbeSgtJsonFileParse::GetAttrPrefix() const {
  return attr_prefix_;
}
}  // namespace fe

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tiling_memcheck.h"
#include "graph/debug/ge_log.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/math_util.h"
#include "common/checker.h"
#include "register/op_tiling/op_tiling_constants.h"
#include "exe_graph/runtime/tiling_data.h"
#include "graph/utils/op_desc_utils.h"
#include "external/graph/types.h"

namespace optiling {
namespace {
constexpr size_t kMaxTilingDataSize = 16UL * 1024UL;
constexpr ge::char_t const *kMaxTilingSize = "op_para_size";

void TilingAppendDfxShapeInfo(const ge::GeShape &shape,
                              std::vector<int64_t> &tiling_dfx_info_vec) {
  const auto dim_num = shape.GetDimNum();
  if (dim_num > 0) {
    const auto dims = shape.GetDims();
    GELOGI("[TilingAppendDfxShapeInfo] Append shape num: %zu", dim_num);
    tiling_dfx_info_vec.push_back(dim_num);
    for (size_t i = 0; i < dim_num; i++) {
      tiling_dfx_info_vec.push_back(dims[i]);
    }
  }
}

ge::graphStatus SetInputArgsSizeAndDfxShapeInfo(
    const ge::OpDescPtr &op_desc, const std::vector<ge::ArgDesc> &arg_descs,
    std::vector<int64_t> &tiling_vec, std::vector<int64_t> &tiling_dfx_shape_info) {
  // tensor size
  std::map<size_t, std::pair<size_t, size_t>> ir_input_2_range;
  GE_ASSERT_GRAPH_SUCCESS(ge::OpDescUtils::GetIrInputInstanceDescRange(op_desc, ir_input_2_range));
  size_t index = 0UL;
  auto input_descs = op_desc->GetAllInputsDescPtr();
  for (const auto &arg_desc : arg_descs) {
    size_t arg_size = 0UL;
    if (arg_desc.addr_type == ge::AddrType::INPUT_DESC) {
      const auto &ir_range = ir_input_2_range[static_cast<size_t>(arg_desc.ir_idx)];
      GE_ASSERT_GRAPH_SUCCESS(ge::ArgsFormatDesc::GetArgSize(op_desc, arg_desc, arg_size));
      GELOGI("Append input args size, node[%s], ir_idx:%d, arg_size:%zu input num:%zu",
          op_desc->GetNamePtr(), arg_desc.ir_idx, arg_size, ir_range.second);
      GE_ASSERT_TRUE(arg_size > 0UL,
          "Input args size of node: %s should more than 0", op_desc->GetNamePtr());
      tiling_vec.insert(tiling_vec.end(), ir_range.second, static_cast<int64_t>(arg_size));
      index += ir_range.second;
      continue;
    }
    if (arg_desc.addr_type == ge::AddrType::INPUT) {
      const auto &ir_range = ir_input_2_range[static_cast<size_t>(arg_desc.ir_idx)];
      if (ir_range.second == 0UL) {
        GELOGI("Append empty optional input tensor size, node[%s], ir_idx:%d",
            op_desc->GetNamePtr(), arg_desc.ir_idx);
        tiling_vec.emplace_back(0LL);
        continue;
      }
      const auto tensor = input_descs.at(index);
      GE_ASSERT_NOTNULL(tensor);
      int64_t tensor_size = 0LL;
      GE_ASSERT_SUCCESS(ge::TensorUtils::GetSize(*tensor, tensor_size));
      GELOGI("Append input tensor size, node[%s], ir_idx:%d, index: %zu, tensor size: %lld",
          op_desc->GetNamePtr(), arg_desc.ir_idx, index, tensor_size);
      tiling_vec.emplace_back(tensor_size);
      TilingAppendDfxShapeInfo(tensor->GetShape(), tiling_dfx_shape_info);
      index++;
    }
  }
  return ge::SUCCESS;
}

ge::graphStatus SetOutputArgsSizeAndDfxShapeInfo(
    const ge::OpDescPtr &op_desc, const std::vector<ge::ArgDesc> &arg_descs,
    std::vector<int64_t> &tiling_vec,
    std::vector<int64_t> &tiling_dfx_shape_info) {
  // tensor size
  std::map<size_t, std::pair<size_t, size_t>> ir_output_2_range;
  GE_ASSERT_GRAPH_SUCCESS(ge::OpDescUtils::GetIrOutputDescRange(op_desc, ir_output_2_range));
  size_t index = 0UL;
  for (const auto &arg_desc : arg_descs) {
    size_t arg_size = 0UL;
    if (arg_desc.addr_type == ge::AddrType::OUTPUT_DESC) {
      const auto &ir_range = ir_output_2_range[static_cast<size_t>(arg_desc.ir_idx)];
      GE_ASSERT_GRAPH_SUCCESS(ge::ArgsFormatDesc::GetArgSize(op_desc, arg_desc, arg_size));
      GELOGI("Append output args size, node[%s], ir_idx:%d, arg_size:%zu output num:%zu",
            op_desc->GetNamePtr(), arg_desc.ir_idx, arg_size, ir_range.second);
      GE_ASSERT_TRUE(arg_size > 0UL,
          "Output args size of node: %s should more than 0", op_desc->GetNamePtr());
      tiling_vec.insert(tiling_vec.end(), ir_range.second, static_cast<int64_t>(arg_size));
      index += ir_range.second;
      continue;
    }
    if (arg_desc.addr_type == ge::AddrType::OUTPUT) {
      const auto tensor = op_desc->GetOutputDesc(static_cast<uint32_t>(index));
      int64_t tensor_size = 0LL;
      GE_ASSERT_SUCCESS(ge::TensorUtils::GetSize(tensor, tensor_size));
      GELOGI("Append output tensor size, node[%s], ir_idx:%d, index: %zu, tensor size: %lld",
          op_desc->GetNamePtr(), arg_desc.ir_idx, index, tensor_size);
      tiling_vec.emplace_back(tensor_size);
      TilingAppendDfxShapeInfo(tensor.GetShape(), tiling_dfx_shape_info);
      index++;
    }
  }
  return ge::SUCCESS;
}

ge::graphStatus GetMemCheckStartSize(const ge::OpDescPtr &op_desc,
                                     const int64_t origin_tiling_data_size,
                                     int64_t &memcheck_start_size) {
  int64_t ori_param_size = 0LL;
  (void)ge::AttrUtils::GetInt(op_desc, kOriOpParaSize, ori_param_size);
  if (ori_param_size > 0LL) {
    // tik场景下TilingAppendMem添加的数据需要从偏移为ori_param_size的地址开始添加，此处需要将DataSize设置成ori_param_size
    GE_ASSERT_TRUE(origin_tiling_data_size <= ori_param_size);
    GELOGI("Current tiling data size: %zu, set ori_para_size to %lld by attr, op_name: %s",
          origin_tiling_data_size, ori_param_size, op_desc->GetNamePtr());
  } else {
    ori_param_size = ((origin_tiling_data_size + sizeof(int64_t) - 1UL) / sizeof(int64_t)) * sizeof(int64_t);
    GELOGI("Current tiling data size: %zu, set ori_param_size to %lld by aligned by %zu, op_name: %s",
          origin_tiling_data_size, ori_param_size, sizeof(int64_t), op_desc->GetNamePtr());
  }
  memcheck_start_size = ori_param_size - origin_tiling_data_size;
  return ge::SUCCESS;
}
}

ge::graphStatus TilingMemCheck::ConstructMemCheckInfo(const ge::OpDescPtr &op_desc,
                                                      const OpRunInfoV2 &run_info,
                                                      const std::vector<ge::ArgDesc> &arg_descs,
                                                      std::string &memcheck_info) {
  GE_ASSERT_NOTNULL(op_desc);
  bool value = false;
  if ((!ge::AttrUtils::GetBool(op_desc, kMemoryCheck, value)) || (!value)) {
    GELOGI("Memcheck is not enable, op name: %s", op_desc->GetNamePtr());
    return ge::SUCCESS;
  }
  const int64_t tiling_data_size = static_cast<int64_t>(run_info.GetAllTilingData().str().size());
  if (tiling_data_size == 0) {
    return ge::SUCCESS;
  }
  GE_ASSERT_TRUE(!arg_descs.empty(),
      "Node: %s has no args fomrat, can not support memory check", op_desc->GetNamePtr());
  // tiling
  int64_t max_size = -1;
  if (!ge::AttrUtils::GetInt(op_desc, kMaxTilingSize, max_size) || max_size < 0) {
    GELOGI("No max tiling size in opdesc.");
    max_size = static_cast<int64_t>(kMaxTilingDataSize);
  }
  const auto memcheck_info_capcity =
      ge::RoundUp(static_cast<uint64_t>(max_size), sizeof(uintptr_t));
  GELOGI("Get memcheck info capcity: %zu, op_name: %s", memcheck_info_capcity, op_desc->GetNamePtr());
  const auto memcheck_data_holder = gert::TilingData::CreateCap(memcheck_info_capcity);
  auto memcheck_data = reinterpret_cast<gert::TilingData *>(memcheck_data_holder.get());
  int64_t memcheck_start_size = 0L;
  GE_ASSERT_SUCCESS(GetMemCheckStartSize(op_desc, tiling_data_size, memcheck_start_size));
  memcheck_data->SetDataSize(static_cast<size_t>(memcheck_start_size));
  std::vector<int64_t> tiling_vec;
  std::vector<int64_t> tiling_dfx_shape_info;
  GE_ASSERT_SUCCESS(SetInputArgsSizeAndDfxShapeInfo(op_desc, arg_descs, tiling_vec, tiling_dfx_shape_info));
  GE_ASSERT_SUCCESS(SetOutputArgsSizeAndDfxShapeInfo(op_desc, arg_descs, tiling_vec, tiling_dfx_shape_info));
  (void)tiling_vec.insert(tiling_vec.cend(),
      run_info.GetAllWorkspaces().cbegin(), run_info.GetAllWorkspaces().cend());
  (void)tiling_vec.insert(tiling_vec.cend(), tiling_dfx_shape_info.cbegin(), tiling_dfx_shape_info.cend());
  // append tensor size
  if (!tiling_vec.empty()) {
    GE_ASSERT_SUCCESS(memcheck_data->Append(tiling_vec.data(), tiling_vec.size()));
  }
  // append total size
  GE_ASSERT_SUCCESS(memcheck_data->Append(static_cast<int64_t>(memcheck_data->GetDataSize()
      + tiling_data_size)));
  GELOGI("Op name[%s] memcheck info size: %lld", op_desc->GetNamePtr(), memcheck_data->GetDataSize());
  memcheck_info = std::string(reinterpret_cast<ge::char_t *>(memcheck_data->GetData()), memcheck_data->GetDataSize());
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
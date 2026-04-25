/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "micro_api_call_factory.h"
#include "ascir_ops.h"

#include "micro_load_api_call.h"

namespace {
// 数据类型大小常量定义
constexpr int DTYPE_SIZE_1BYTE = 1;
constexpr int DTYPE_SIZE_2BYTE = 2;
constexpr int DTYPE_SIZE_4BYTE = 4;
constexpr int DTYPE_SIZE_8BYTE = 8;

// 根据dtype名称获取字节大小（通用实现，支持标准命名格式）
// 基于名称中的位数判断：int8_t/uint8_t → 1字节，int16_t/uint16_t/half → 2字节，等等
uint32_t GetDtypeSizeByName(const std::string &dtype_name) {
  // half 是特殊名称，固定为2字节
  if (dtype_name == "half") {
    return DTYPE_SIZE_2BYTE;
  }
  // float 是特殊名称，固定为4字节
  if (dtype_name == "float") {
    return DTYPE_SIZE_4BYTE;
  }
  // double 是特殊名称，固定为8字节
  if (dtype_name == "double") {
    return DTYPE_SIZE_8BYTE;
  }
  // 从名称中提取数字位数（如 int32_t 提取 32）
  for (size_t i = 0; i < dtype_name.size(); ++i) {
    if (std::isdigit(dtype_name[i])) {
      uint32_t bits = 0;
      while (i < dtype_name.size() && std::isdigit(dtype_name[i])) {
        bits = bits * 10 + (dtype_name[i] - '0');
        ++i;
      }
      return bits / 8;  // 位数转字节
    }
  }
  return DTYPE_SIZE_4BYTE;  // 默认4字节
}

// 根据dtype字节大小返回对应的uint类型名称
std::string GetUintDtypeNameBySize(uint32_t dtype_size) {
  if (dtype_size == DTYPE_SIZE_1BYTE) {
    return "uint8_t";
  } else if (dtype_size == DTYPE_SIZE_2BYTE) {
    return "uint16_t";
  } else if (dtype_size == DTYPE_SIZE_4BYTE) {
    return "uint32_t";
  } else if (dtype_size == DTYPE_SIZE_8BYTE) {
    return "uint64_t";
  }
  return "uint32_t";
}

// 根据dtype转换比例确定LoadDist模式，并计算剩余需要的UnPack序列
// 支持的LoadDist UNPACK模式：DIST_UNPACK_B8(1→2), DIST_UNPACK_B16(2→4), DIST_UNPACK_B32(4→8), DIST_UNPACK4_B8(1→4)
// UnPack只支持三种路径：uint8→uint16、uint16→uint32、uint32→uint64
void DetermineLoadDistAndUnPackSequence(uint32_t input_dtype_size, uint32_t max_dtype_size, std::string &dist,
                                        int &remaining_unpack_times, std::vector<std::string> &remaining_dtype_sequence,
                                        std::string &load_result_dtype) {
  if (max_dtype_size <= input_dtype_size) {
    load_result_dtype = GetUintDtypeNameBySize(input_dtype_size);
    return;
  }

  // dist 已有值（如广播模式）时，不使用 LoadDist UNPACK，全部通过 UnPack 实现
  uint32_t load_result_size = input_dtype_size;  // LoadDist 处理后的 dtype 大小
  if (dist.empty()) {
    // 根据输入字节大小选择最优 LoadDist 模式
    if (input_dtype_size == DTYPE_SIZE_1BYTE) {
      // 1字节：优先用 DIST_UNPACK4_B8 (→4字节)，其次 DIST_UNPACK_B8 (→2字节)
      dist = (max_dtype_size >= DTYPE_SIZE_4BYTE) ? "DIST_UNPACK4_B8" : "DIST_UNPACK_B8";
      load_result_size = (max_dtype_size >= DTYPE_SIZE_4BYTE) ? DTYPE_SIZE_4BYTE : DTYPE_SIZE_2BYTE;
    } else if (input_dtype_size == DTYPE_SIZE_2BYTE) {
      dist = "DIST_UNPACK_B16";  // →4字节
      load_result_size = DTYPE_SIZE_4BYTE;
    } else if (input_dtype_size == DTYPE_SIZE_4BYTE) {
      dist = "DIST_UNPACK_B32";  // →8字节
      load_result_size = DTYPE_SIZE_8BYTE;
    }
  }

  // LoadDist 处理后的 dtype 名称
  load_result_dtype = GetUintDtypeNameBySize(load_result_size);

  // 计算从 load_result_size 到 max_dtype_size 需要的 UnPack 序列
  if (load_result_size < max_dtype_size) {
    remaining_unpack_times = 0;
    uint32_t current_size = load_result_size;
    while (current_size < max_dtype_size) {
      current_size *= 2;
      remaining_unpack_times++;
      if (current_size == DTYPE_SIZE_2BYTE) {
        remaining_dtype_sequence.push_back("uint16_t");
      } else if (current_size == DTYPE_SIZE_4BYTE) {
        remaining_dtype_sequence.push_back("uint32_t");
      } else if (current_size == DTYPE_SIZE_8BYTE) {
        remaining_dtype_sequence.push_back("uint64_t");
      }
    }
  }
}

// MaskReg Load：从 uint8_t UnPack 到 max_dtype_size
void GenerateMaskRegLoad(const codegen::MicroApiTensor *tensor_ptr, const codegen::Tensor *ub_tensor,
                         const codegen::CallParam &param, std::stringstream &ss) {
  ss << "AscendC::MicroAPI::LoadAlign(" << *tensor_ptr << ", " << *ub_tensor << " + " << param.offset << ");"
     << std::endl;

  if (!param.max_dtype_size.empty()) {
    uint32_t max_dtype_size = GetDtypeSizeByName(param.max_dtype_size);

    // MaskReg UnPack：每次 UnPack 将 1bit → 2bit，需要多次 UnPack 达到目标位宽
    int unpack_times = 0;
    uint32_t current_size = DTYPE_SIZE_1BYTE;
    while (current_size < max_dtype_size) {
      current_size *= 2;
      unpack_times++;
    }

    // 执行 MaskReg UnPack
    for (int i = 0; i < unpack_times; ++i) {
      ss << "AscendC::MicroAPI::MaskUnPack(" << *tensor_ptr << ", " << *tensor_ptr << ");" << std::endl;
    }
  }
}
}  // namespace

namespace codegen {
Status MicroLoadApiCall::Generate(const TensorManager &tensor_mng, const TPipe &tpipe, CallParam &param,
                                  string &result) {
  std::stringstream ss;
  auto tensor_id = GetOutputTensorIdByIndex(0);
  GE_ASSERT_NOTNULL(tensor_mng.GetTensor(tensor_id));

  auto tensor_ptr = tensor_mng.GetTensor(tensor_id);
  bool is_mask_reg = tensor_ptr->init_as_mask_reg_;

  // MaskReg 场景
  if (is_mask_reg) {
    GenerateMaskRegLoad(tensor_ptr, tpipe.GetTensor(this->GetInputTensorIdByIndex(0)), param, ss);
    result = ss.str();
    return ge::SUCCESS;
  }

  // 普通 RegTensor 场景
  auto input_dtype = tensor_ptr->dtype_;
  string input_dtype_name;
  Tensor::DtypeName(input_dtype, input_dtype_name);
  uint32_t input_dtype_size = ge::GetSizeByDataType(input_dtype);

  // 根据dtype转换比例确定LoadDist模式
  // 优先使用已有的dist_设置（如广播场景），否则根据dtype比例设置unpack模式
  int remaining_unpack_times = 0;                     // LoadDist无法处理的UnPack次数
  std::vector<std::string> remaining_dtype_sequence;  // LoadDist处理后还需UnPack的dtype序列
  std::string load_result_dtype;                      // LoadDist处理后RegTensor的实际dtype（uint类型）

  if (!param.max_dtype_size.empty()) {
    uint32_t max_dtype_size = GetDtypeSizeByName(param.max_dtype_size);
    DetermineLoadDistAndUnPackSequence(input_dtype_size, max_dtype_size, this->dist_, remaining_unpack_times,
                                       remaining_dtype_sequence, load_result_dtype);
  } else {
    load_result_dtype = GetUintDtypeNameBySize(input_dtype_size);
  }

  // Load
  if (!this->dist_.empty()) {
    ss << "AscendC::MicroAPI::LoadAlign<" << input_dtype_name << ", AscendC::MicroAPI::LoadDist::" << this->dist_
       << ">(" << *tensor_ptr << ", " << *(tpipe.GetTensor(this->GetInputTensorIdByIndex(0))) << " + " << param.offset
       << ");" << std::endl;
  } else {
    ss << "AscendC::MicroAPI::LoadAlign(" << *tensor_ptr << ", " << *(tpipe.GetTensor(this->GetInputTensorIdByIndex(0)))
       << " + " << param.offset << ");" << std::endl;
  }

  // 处理LoadDist无法覆盖的剩余UnPack（如uint8→uint64需要LoadAlign处理1→4后再UnPack 4→8）
  // UnPack的T和U均使用对应位宽的uint类型
  for (int i = 0; i < remaining_unpack_times && i < static_cast<int>(remaining_dtype_sequence.size()); ++i) {
    // 当前dtype和目标dtype相同时，不需要UnPack
    if (remaining_dtype_sequence[i] == load_result_dtype) {
      continue;
    }
    ss << "AscendC::MicroAPI::UnPack<" << remaining_dtype_sequence[i] << ", " << load_result_dtype << ">("
       << *tensor_ptr << ", " << *tensor_ptr << ");" << std::endl;
    load_result_dtype = remaining_dtype_sequence[i];
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status MicroLoadApiCall::Init(const ascir::NodeView &node) {
  (void)node;
  return ge::SUCCESS;
}

// 对于DIST_BRC_XXX属性，由于Init函数入参不包含TPipe字段，导致无法拿到输入tensor的stride信息，去判断是否需要使用DIST_BRC_XXX模式
// 因此需要在Generate函数中额外判断一次
// 典型场景: src0 (A0, B1) + src(A0, A1)
// src0在Load时，随路完成尾轴brc, 根据尾轴stride是否为0，判断是否采用尾轴brc
Status MicroLoadApiCall::UpdateDistModeByStrideInfo(const TPipe &tpipe) {
  auto tensor_id = GetInputTensorIdByIndex(0);
  const Tensor *tensor_ptr = tpipe.GetTensor(tensor_id);
  GE_ASSERT_NOTNULL(tensor_ptr);
  ascir::SizeExpr last_dim_stride = tensor_ptr->vectorized_strides.back();
  if (ge::SymbolicUtils::StaticCheckEq(last_dim_stride.Simplify(), ge::sym::kSymbolZero) != ge::TriBool::kTrue) {
    // 尾轴stride不为0，默认采用DIST_NORM加载
    return ge::SUCCESS;
  }

  bool is_all_zero = std::all_of(
      tensor_ptr->vectorized_strides.begin(), tensor_ptr->vectorized_strides.end(), [](const ascir::SizeExpr &stride) {
        return ge::SymbolicUtils::StaticCheckEq(stride.Simplify(), ge::sym::kSymbolZero) == ge::TriBool::kTrue;
      });
  if (is_all_zero) {
    // 如果stride全部为0，也是用DIST_NORM模式进行加载
    return ge::SUCCESS;
  }

  std::map<int, string> LOAD_BRC_DIST_MODE = {
      {DTYPE_SIZE_1BYTE, "DIST_BRC_B8"}, {DTYPE_SIZE_2BYTE, "DIST_BRC_B16"}, {DTYPE_SIZE_4BYTE, "DIST_BRC_B32"}};
  auto dtype_size = ge::GetSizeByDataType(tensor_ptr->dtype);
  this->dist_ = LOAD_BRC_DIST_MODE[dtype_size];
  return ge::SUCCESS;
}

static MicroApiCallRegister<MicroLoadApiCall> register_micro_load_api_call("MicroLoadApiCall");
}  // namespace codegen
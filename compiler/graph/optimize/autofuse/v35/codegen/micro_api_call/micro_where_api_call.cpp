/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "micro_api_call_factory.h"
#include "ascir_ops.h"

#include "micro_where_api_call.h"

namespace {
// 数据类型大小常量定义
constexpr int DTYPE_SIZE_1BYTE = 1;
constexpr int DTYPE_SIZE_2BYTE = 2;
constexpr int DTYPE_SIZE_4BYTE = 4;
constexpr int DTYPE_SIZE_8BYTE = 8;
}  // namespace

namespace codegen {
// 生成指定次数的MaskPack或MaskUnPack代码
void GenerateMaskOperations(std::stringstream &ss, const std::string &mask_reg, const std::string &op, int times) {
  for (int i = 0; i < times; ++i) {
    ss << "AscendC::MicroAPI::" << op << "(" << mask_reg << ", " << mask_reg << ");\n";
  }
}

Status MicroWhereApiCall::Init(const ascir::NodeView &node) {
  this->from_load_ = false;
  this->from_compare_ = false;
  this->t2_dtype_size_ = DTYPE_SIZE_1BYTE;
  this->compare_t1_dtype_size_ = DTYPE_SIZE_1BYTE;

  // 判断第一个输入的来源
  auto in_node = std::dynamic_pointer_cast<ge::AscNode>(node->inputs[0].anchor.GetOwnerNode());
  const std::string &in_type = in_node->GetType();
  if (in_type == "Load") {
    this->from_load_ = true;
  } else if (in_type == "Ge" || in_type == "Eq" || in_type == "Le" || in_type == "Ne" || in_type == "Gt" ||
             in_type == "Lt") {
    this->from_compare_ = true;
    // 获取compare输入的T1类型的数据大小
    if (in_node->inputs.Size() >= 1) {
      this->compare_t1_dtype_size_ = ge::GetSizeByDataType(in_node->inputs[0].attr.dtype);
    }
  }

  // 获取T2类型的数据大小（第二个输入的类型）
  if (node->inputs.Size() >= 2) {
    this->t2_dtype_size_ = ge::GetSizeByDataType(node->inputs[1].attr.dtype);
  }

  return ge::SUCCESS;
}

Status MicroWhereApiCall::Generate(const codegen::TensorManager &tensor_mng, [[maybe_unused]] const TPipe &tpipe,
                                   CallParam &param, string &result) {
  (void)param;
  std::stringstream ss;

  // 处理MaskReg的Pack/UnPack
  for (auto in_arg : this->inputs_) {
    GE_ASSERT_NOTNULL(tensor_mng.GetTensor(in_arg.second));
    if (tensor_mng.GetTensor(in_arg.second)->init_as_mask_reg_ == true) {
      const std::string &mask_reg = tensor_mng.GetTensor(in_arg.second)->name;

      if (this->from_load_) {
        // 来自load的场景：BOOL mask (1-byte) -> T2位宽
        // MaskUnPack次数 = log2(T2位宽/1字节)
        // T2=1byte: 0次, T2=2byte: 1次, T2=4byte: 2次, T2=8byte: 3次
        int unpack_times = (this->t2_dtype_size_ >= DTYPE_SIZE_8BYTE)   ? 3
                           : (this->t2_dtype_size_ >= DTYPE_SIZE_4BYTE) ? 2
                           : (this->t2_dtype_size_ >= DTYPE_SIZE_2BYTE) ? 1
                                                                        : 0;
        GenerateMaskOperations(ss, mask_reg, "MaskUnPack", unpack_times);
      } else if (this->from_compare_) {
        // 来自compare的场景：根据T1和T2的位宽比例确定操作和次数
        if (this->compare_t1_dtype_size_ > this->t2_dtype_size_) {
          // T1位宽 > T2位宽：MaskPack
          int ratio = this->compare_t1_dtype_size_ / this->t2_dtype_size_;
          int pack_times = (ratio == 8) ? 3 : (ratio >= 4) ? 2 : (ratio >= 2) ? 1 : 0;
          GenerateMaskOperations(ss, mask_reg, "MaskPack", pack_times);
        } else if (this->compare_t1_dtype_size_ < this->t2_dtype_size_) {
          // T1位宽 < T2位宽：MaskUnPack
          int ratio = this->t2_dtype_size_ / this->compare_t1_dtype_size_;
          int unpack_times = (ratio == 8) ? 3 : (ratio >= 4) ? 2 : (ratio >= 2) ? 1 : 0;
          GenerateMaskOperations(ss, mask_reg, "MaskUnPack", unpack_times);
        }
        // T1位宽 == T2位宽：不需要Pack/UnPack
      }
      break;  // 只处理第一个MaskReg输入
    }
  }

  ss << "AscendC::MicroAPI::" << this->api_name_ << "(";
  for (auto out_arg : this->outputs_) {
    GE_ASSERT_NOTNULL(tensor_mng.GetTensor(out_arg.second));
    ss << *(tensor_mng.GetTensor(out_arg.second)) << ", ";
  }
  for (auto in_arg : this->inputs_) {
    GE_ASSERT_NOTNULL(tensor_mng.GetTensor(in_arg.second));
    if (tensor_mng.GetTensor(in_arg.second)->init_as_mask_reg_ == false) {
      ss << *(tensor_mng.GetTensor(in_arg.second)) << ", ";
    }
  }
  bool first = true;
  for (auto in_arg : this->inputs_) {
    if (tensor_mng.GetTensor(in_arg.second)->init_as_mask_reg_ == true) {
      if (!first) {
        ss << ", ";
      }
      first = false;
      ss << *(tensor_mng.GetTensor(in_arg.second));
    }
  }
  ss << ");" << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

static MicroApiCallRegister<MicroWhereApiCall> register_micro_where_api_call("MicroWhereApiCall");
}  // namespace codegen

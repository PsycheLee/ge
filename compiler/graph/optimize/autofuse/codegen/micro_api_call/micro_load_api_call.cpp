/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "micro_api_call_factory.h"
#include "ascir_ops.h"

#include "micro_load_api_call.h"

namespace {
// 数据类型大小常量定义
constexpr int DTYPE_SIZE_1BYTE = 1;
constexpr int DTYPE_SIZE_2BYTE = 2;
constexpr int DTYPE_SIZE_4BYTE = 4;
constexpr int DTYPE_SIZE_8BYTE = 8;
}  // namespace

namespace codegen {
Status MicroLoadApiCall::Generate(const TensorManager &tensor_mng, const TPipe &tpipe, CallParam &param,
                                  string &result) {
  std::stringstream ss;
  auto tensor_id = GetOutputTensorIdByIndex(0);
  GE_ASSERT_NOTNULL(tensor_mng.GetTensor(tensor_id));
  ss << "AscendC::MicroAPI::DataCopy";
  if (!dist_.empty()) {
    auto dtype = tensor_mng.GetTensor(tensor_id)->dtype_;
    string dtype_name;
    Tensor::DtypeName(dtype, dtype_name);
    ss << "<" << dtype_name << ", AscendC::MicroAPI::LoadDist::" << this->dist_ << ">";
  }
  ss << "(" << *(tensor_mng.GetTensor(tensor_id)) << ", "
     << *(tpipe.GetTensor(this->GetInputTensorIdByIndex(0))) << " + " << param.offset << ");" << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

Status MicroLoadApiCall::Init(const ascir::NodeView &node) {
  this->dist_ = "";
    for (auto outAnchor : node->GetAllOutAnchors()) {
    GE_ASSERT_NOTNULL(outAnchor);
    GE_ASSERT_NOTNULL(outAnchor->GetFirstPeerAnchor());
    auto out_node = std::dynamic_pointer_cast<ge::AscNode>(outAnchor->GetFirstPeerAnchor()->GetOwnerNode());
    if (ge::ops::IsOps<ge::ascir_op::Cast>(out_node)) {
      auto in_dtype_size = ge::GetSizeByDataType(out_node->inputs[0].attr.dtype);
      auto out_dtype_size = ge::GetSizeByDataType(out_node->outputs[0].attr.dtype);
      if (in_dtype_size == DTYPE_SIZE_1BYTE && out_dtype_size == DTYPE_SIZE_2BYTE) {
        this->dist_ = "DIST_UNPACK_B8";
      } else if (in_dtype_size == DTYPE_SIZE_2BYTE && out_dtype_size == DTYPE_SIZE_4BYTE) {
        this->dist_ = "DIST_UNPACK_B16";
      } else if (in_dtype_size == DTYPE_SIZE_1BYTE && out_dtype_size == DTYPE_SIZE_4BYTE) {
        this->dist_ = "DIST_UNPACK4_B8";
      } else if (in_dtype_size == DTYPE_SIZE_4BYTE && out_dtype_size == DTYPE_SIZE_8BYTE) {
        this->dist_ = "DIST_UNPACK_B32";
      }
    }
  }
  return ge::SUCCESS;
}

static MicroApiCallRegister<MicroLoadApiCall> register_micro_load_api_call("MicroLoadApiCall");
}  // namespace codegen
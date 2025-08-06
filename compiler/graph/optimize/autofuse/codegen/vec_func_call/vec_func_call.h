/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef __AUTOFUSE_VEC_FUNC_CALL_H__
#define __AUTOFUSE_VEC_FUNC_CALL_H__
#include "../codegen_kernel.h"

namespace codegen {
class VfCall : public ApiCall {
 public:
  explicit VfCall(const std::string &api_name = "VfCall", uint32_t unroll_num = 1)
      : ApiCall(api_name), unroll_num_(unroll_num) {}
  ~VfCall() final = default;

  // 生成vf func的定义
  Status GenerateFuncDefinition(const Tiler &tiler, std::stringstream &ss) const {
    // todo:待实现
    return ge::SUCCESS;
  };

  // 生成vf func的调用
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  std::string &result) const override {
    // todo:待实现
    return ge::SUCCESS;
  }
  status ParseAttr(const ascir::NodeView *node) override {
    // todo:待实现
    return ge::SUCCESS;
  }

 private:

 private:
  uint32_t unroll_num_{1};
  std::vector<MicroApiCall> micro_api_calls_;
};
}  // namespace codegen
#endif // __AUTOFUSE_CLIP_BY_VALUE_API_CALL_H__
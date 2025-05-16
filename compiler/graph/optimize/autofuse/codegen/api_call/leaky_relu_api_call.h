/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef __AUTOFUSE_LEAKY_RELU__API_CALL_H__
#define __AUTOFUSE_LEAKY_RELU__API_CALL_H__
#include "../codegen_kernel.h"

namespace codegen {
class LeakyReluApiCall : public ApiCall {
public:
  explicit LeakyReluApiCall(const ascir::NodeView &node) : ApiCall(node) {}
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
    std::string &result) const override;
  Status ParseAttr(const ascir::NodeView &node) override;
  ~LeakyReluApiCall() final = default;
private:
  Status Generate(std::string binaryname, const TPipe &tpipe,
    const std::vector<ascir::AxisId> &current_axis,
    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
    const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;
  
  float negative_slope = 0.0;
};
}
#endif // __AUTOFUSE_LEAKY_RELU__API_CALL_H__
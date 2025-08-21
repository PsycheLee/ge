/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef __AUTOFUSE_BROADCAST_API_CALL_H__
#define __AUTOFUSE_BROADCAST_API_CALL_H__
#include "../codegen_kernel.h"

namespace codegen {
class BroadcastApiCall : public ApiCall {
 public:
  explicit BroadcastApiCall(const std::string &api_name) : ApiCall(api_name) {}
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  std::string &result) const override;
  ~BroadcastApiCall() final = default;

 public:
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;
};

bool IsBroadcastConstantTensor(const Tensor &tensor);
void BroadcastScalar(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &in,
                            const Tensor &out, std::string &result);
}  // namespace codegen
#endif  // __AUTOFUSE_BROADCAST_API_CALL_H__
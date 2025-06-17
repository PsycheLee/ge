/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __AUTOFUSE_STORE_API_CALL_H__
#define __AUTOFUSE_STORE_API_CALL_H__

#include "../codegen_kernel.h"

namespace codegen {
class StoreApiCall final : public ApiCall {
 public:
  explicit StoreApiCall(const std::string &api_name) : ApiCall(api_name) {}
  ~StoreApiCall() final = default;

  Status PreProcess(const TPipe &tpipe,
                    const std::vector<ascir::AxisId> &current_axis,
                    const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                    std::string &result) const override;

 protected:
  Status ParseAttr(const ascir::NodeView &node) override;

 private:
  std::vector<ge::Expression> repeats_;
};
}  // namespace codegen

#endif  // __AUTOFUSE_STORE_API_CALL_H__

/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef __AUTOFUSE_CLIP_BY_VALUE_API_CALL_H__
#define __AUTOFUSE_CLIP_BY_VALUE_API_CALL_H__
#include "../codegen_kernel.h"

namespace codegen {
class BinaryApicall : public ApiCall {
public:
  explicit BinaryApicall(const std::string &api_name) : ApiCall(api_name) {}
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
      std::string &result) const override;
  Status Init(const ascir::NodeView &node) override;
  ~BinaryApicall() final = default;
private:
  Status Generate(const TPipe &tpipe,
    const std::vector<ascir::AxisId> &current_axis,
    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
    const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;

  Status BrcInlineGenerate(const TPipe &tpipe,
    const std::vector<ascir::AxisId> &current_axis,
    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
    const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;

  static std::string GetAscendApiName(const std::string &api_name) ;
    static bool IsUbScalar(const Tensor &tensor);
    static bool IsConstScalar(const Tensor &tensor);
    static bool IsAnyScalar(const Tensor &tensor);
    static std::string GetScalarValue(const Tensor &tensor);
private:
  bool generalized_brc_inline_scene = false;
  std::vector<uint8_t> input_idx_2_brc_inline;
};
}
#endif // __AUTOFUSE_CLIP_BY_VALUE_API_CALL_H__
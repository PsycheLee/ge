/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_PASSES_FOLDING_KERNEL_REDUCE_PROD_KERNEL_H_
#define GE_GRAPH_PASSES_FOLDING_KERNEL_REDUCE_PROD_KERNEL_H_

#include <vector>

#include "host_kernels/kernel.h"

namespace ge {
class ReduceProdKernel : public Kernel {
 public:
  Status Compute(const ge::OpDescPtr op_desc_ptr, const std::vector<ge::ConstGeTensorPtr> &input,
                 std::vector<ge::GeTensorPtr> &v_output) override;

 private:
  Status ReduceProdCheck(const ge::OpDescPtr &op_desc_ptr, const std::vector<ConstGeTensorPtr> &input) const;
  Status ComputeNoAxis(const ge::OpDescPtr &op_desc_ptr, const std::vector<ConstGeTensorPtr> &input,
                       ge::GeTensorPtr output_ptr) const;
  Status AxisCal(const std::vector<ConstGeTensorPtr> &input);
  Status DataCal(const std::vector<ConstGeTensorPtr> &input, ge::GeTensorPtr output_ptr) const;
  void ShapeCal(const ge::OpDescPtr &op_desc_ptr, const std::vector<ConstGeTensorPtr> &input,
                ge::GeTensorPtr output_ptr) const;

  int64_t axis_dim_;
  int64_t head_dim_;
  int64_t end_dim_;
};
}  // namespace ge

#endif  // GE_GRAPH_PASSES_FOLDING_KERNEL_REDUCE_PROD_KERNEL_H_

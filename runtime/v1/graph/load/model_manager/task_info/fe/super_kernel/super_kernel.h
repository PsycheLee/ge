/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef SUPER_KERNEL_H
#define SUPER_KERNEL_H

#include "framework/common/fmk_error_codes.h"
#include "framework/common/debug/log.h"
#include "runtime/rt.h"
#include "graph/load/model_manager/davinci_model.h"

namespace ge {
namespace skt {
class SuperKernel {
 private:
  void *device_args_addr_ = nullptr;
  const void *func_stub_;
  void *dev_nav_table_;
  uint64_t nav_table_size_;
  uint32_t block_dim_;
  DavinciModel *davinci_model_;

  static void SetTaskTag(const char_t *const op_name);

 public:
  SuperKernel(const void *const stub, void *const ptr, const uint64_t sz, const uint32_t dim,
              DavinciModel *davinci_model)
      : func_stub_(stub), dev_nav_table_(ptr), nav_table_size_(sz), block_dim_(dim), davinci_model_(davinci_model) {}
  ~SuperKernel() = default;
  Status Launch(rtStream_t stream, const uint32_t dump_flag);
  Status Launch(rtStream_t stream, const uint32_t dump_flag, const char_t *const op_name);
  const void *GetFuncStub() const { return func_stub_; }
  uint64_t GetNavTableSize() const { return nav_table_size_; }
  uint32_t GetBlockDim() const { return block_dim_; }
  void *GetNavTablePtr() const { return dev_nav_table_; }
  void *GetDeviceArgsPtr() const { return device_args_addr_; }
};
}  // namespace skt
}  // namespace ge
#endif

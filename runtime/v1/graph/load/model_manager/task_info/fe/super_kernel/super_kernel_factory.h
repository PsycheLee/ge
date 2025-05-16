/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef SUPER_KERNEL_FACTORY_H
#define SUPER_KERNEL_FACTORY_H

#include <vector>
#include "graph/load/model_manager/task_info/fe/super_kernel/super_kernel.h"
#include "framework/common/debug/log.h"
#include "mmpa/mmpa_api.h"
#include "external/graph/types.h"
#include "graph/load/model_manager/davinci_model.h"

namespace ge {
namespace skt {
class SuperKernelFactory {
 private:
  void *func_stub_ = nullptr;
  void *func_ptr_ = nullptr;
  void *handle_ = nullptr;
  std::string sk_stub_name_ = "super_kernel_template";
  bool is_init_ = false;
  SuperKernelFactory() = default;
  ~SuperKernelFactory() {
    if (handle_ != nullptr) {
      GELOGI("SKT: SKT LIB PATH release.");
      if (mmDlclose(handle_) != 0) {
        const ge::char_t *error = mmDlerror();
        GE_IF_BOOL_EXEC(error == nullptr, error = "");
        GELOGW("failed to close handle, message: %s", error);
      }
    }
  };

 public:
  SuperKernelFactory(SuperKernelFactory const &) = delete;
  void operator=(SuperKernelFactory const &) & = delete;
  static SuperKernelFactory &GetInstance();
  Status Init();
  Status FuseKernels(const std::vector<const void *> &stub_func_list, const std::vector<void *> &args_addr_list,
                     const uint32_t block_dim, std::unique_ptr<skt::SuperKernel> &h,
                     DavinciModel *davinci_model) const;
};
}  // namespace skt
}  // namespace ge
#endif

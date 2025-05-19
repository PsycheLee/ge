/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "graph/load/model_manager/task_info/fe/super_kernel/super_kernel_factory.h"
#include "runtime/kernel.h"
#include "macro_utils/dt_public_unscope.h"

namespace ge {
class UtestSuperKernelFactory : public testing::Test {
 protected:
  void SetUp() {
    skt::SuperKernelFactory::GetInstance().Init();
  }

  void TearDown() {
    skt::SuperKernelFactory::GetInstance().Init();
  }
};

TEST_F(UtestSuperKernelFactory, test_fuse_kernels) {
  std::vector<const void *> stub_func_list = {(void *)0x1234, (void *)0x1111};
  std::vector<void *> args_addr_list = { (void*)0x1234, (void*)0x1111 };
  std::unique_ptr<skt::SuperKernel> h;
  std::shared_ptr<ModelListener> listener;
  DavinciModel davinciModel(0, listener);
  Status ret = skt::SuperKernelFactory::GetInstance().FuseKernels(stub_func_list, args_addr_list, 32, h, &davinciModel);
  EXPECT_EQ(ret, ge::SUCCESS);
}

}

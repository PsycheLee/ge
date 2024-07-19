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
#include "graph/load/model_manager/task_info/fe/super_kernel/super_kernel.h"
#include "macro_utils/dt_public_unscope.h"
#include "graph/load/model_manager/task_info/fe/super_kernel/super_kernel_factory.h"

using namespace std;

namespace ge {

class UtestSuperKernel : public testing::Test {
 protected:
  void SetUp() {
    skt::SuperKernelFactory::GetInstance().Init();
  }

  void TearDown() {}
};

TEST_F(UtestSuperKernel, launch_01) {

  rtStream_t stream = nullptr;
  rtStreamCreate(&stream, 0);

  std::unique_ptr<skt::SuperKernel> super_kernel = nullptr;
  EXPECT_EQ(skt::SuperKernelFactory::GetInstance().FuseKernels(
    { stream, stream }, { stream, stream }, 32, super_kernel), SUCCESS);

  EXPECT_EQ(super_kernel->Launch(stream, 0), SUCCESS);

  rtFree(super_kernel->GetNavTablePtr());
  rtFree(super_kernel->GetDeviceArgsPtr());
  rtStreamDestroy(stream);
}

TEST_F(UtestSuperKernel, launch_02) {

  rtStream_t stream = nullptr;
  rtStreamCreate(&stream, 0);

  std::unique_ptr<skt::SuperKernel> super_kernel = nullptr;
  EXPECT_EQ(skt::SuperKernelFactory::GetInstance().FuseKernels(
    { stream, stream }, { stream, stream }, 32, super_kernel), SUCCESS);

  EXPECT_EQ(super_kernel->Launch(stream, 0, "op_name"), SUCCESS);

  rtFree(super_kernel->GetNavTablePtr());
  rtFree(super_kernel->GetDeviceArgsPtr());
  rtStreamDestroy(stream);
}
}  // namespace ge

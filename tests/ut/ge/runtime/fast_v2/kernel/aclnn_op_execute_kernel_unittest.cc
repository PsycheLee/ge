/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#define private public
#include "base/registry/op_impl_space_registry_v2.h"
#undef private
#include "faker/kernel_run_context_facker.h"
#include "stub/gert_runtime_stub.h"

namespace gert {
using namespace ge;

class AclNNOpExecuteKernelUT : public testing::Test {
 public:
  KernelRegistry &registry = KernelRegistry::GetInstance();
};

ge::graphStatus OpExecuteDoNothing(OpExecuteContext *) {
  return ge::GRAPH_SUCCESS;
}

TEST_F(AclNNOpExecuteKernelUT, AclNNOpExecuteKernelUT_GetSpaceRegistryV2_success) {
  const std::string node_type = "FOO_OP_EXEC";

  OpImplRegistryHolderPtr registry_holder = make_shared<OpImplRegistryHolder>();
  registry_holder->GetTypesToImpl()["FOO_OP_EXEC"].op_execute_func = OpExecuteDoNothing;
  auto space_registry_bak = DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
  auto space_registry = ge::MakeShared<OpImplSpaceRegistryV2>();
  space_registry->AddRegistry(registry_holder);
  DefaultOpImplSpaceRegistryV2::GetInstance().SetSpaceRegistry(space_registry);

  auto run_context = BuildKernelRunContext(3, 1);

  ASSERT_NE(nullptr, space_registry);
  run_context.value_holder[0].Set(const_cast<char *>(node_type.c_str()), nullptr);
  run_context.value_holder[1].Set(space_registry.get(), nullptr);

  auto find_func = registry.FindKernelFuncs("FindOpExeFunc");
  ASSERT_NE(find_func, nullptr);
  ASSERT_EQ(find_func->run_func(run_context), ge::SUCCESS);
  DefaultOpImplSpaceRegistryV2::GetInstance().SetSpaceRegistry(space_registry_bak);
}
}  // namespace gert
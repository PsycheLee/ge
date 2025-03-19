/* Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================
*/
#include <memory>
#include <gtest/gtest.h>
#include <dlfcn.h>
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "eager_style_graph_builder/all_ops.h"
#include "faker/space_registry_faker.h"
#include "graph/utils/tensor_adapter.h"
#include "common/env_path.h"
#include "common/topo_checker.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/optimize/symbolic/codegen/guard_codegen.h"
#include "attribute_group/attr_group_shape_env.h"
#include "graph/symbolic.h"
#include "graph/utils/attr_utils.h"

namespace ge {
class GuardCodeGenUT : public testing::Test {
 public:
  void SetUp() override {
    gert::LoadDefaultSpaceRegistry();
    auto ascend_install_path = EnvPath().GetAscendInstallPath();
    setenv("ASCEND_OPP_PATH", (ascend_install_path + "/opp").c_str(), 1);
    setenv("LD_LIBRARY_PATH", (ascend_install_path + "/runtime/lib64").c_str(), 1);
    graph_ = EsCreateGraph("Hello");
  }

  void TearDown() override {
    gert::UnLoadDefaultSpaceRegistry();
    EsDestroyGraph(graph_);
    graph_ = nullptr;
    unsetenv("ASCEND_OPP_PATH");
    unsetenv("LD_LIBRARY_PATH");
  }

  EsbGraph *graph_{nullptr};
};
int memfd_create(const char *name, unsigned int flags) {
  return syscall(__NR_memfd_create, name, flags);
}
TEST_F(GuardCodeGenUT, GenGuardCodeAndSimpleTest) {
  dlog_setlevel(0, 1, 0);
  GuardCodegen codegen;
  auto compute_graph = graph_->BuildComputeGraph();
  auto attr = compute_graph->GetOrCreateAttrsGroup<ShapeEnvAttr>();
  EXPECT_NE(attr, nullptr);
  auto symbol0 = attr->CreateSymbol(3, InputSource(0, 0));
  auto symbol1 = attr->CreateSymbol(4, InputSource(0, 1));
  auto symbol2 = attr->CreateSymbol(5, InputSource(0, 2));
  // 产生guard
  auto symbol4 = attr->CreateSymbol(3, InputSource(1, 0));
  auto symbol5 = attr->CreateSymbol(4, InputSource(1, 1));
  auto symbol6 = attr->CreateSymbol(5, InputSource(1, 2));
  EXPECT_SYMBOL_EQ(symbol0, symbol4);
  EXPECT_SYMBOL_EQ(symbol1, symbol5);
  EXPECT_SYMBOL_EQ(symbol2, symbol6);

  // 根据guard生成代码
  EXPECT_EQ(codegen.GuardFuncCodegenAndCompile(compute_graph), ge::GRAPH_SUCCESS);

  // 检查生成的代码
  std::string buffer;
  AttrUtils::GetStr(compute_graph, "_guard_check_so_data", buffer);

  int so_fd = memfd_create("libdemo.so", 0);
  write(so_fd, buffer.c_str(), buffer.size());

  char so_path[128];
  // 通过/proc访问文件描述符对应的"文件"
  snprintf_s(so_path, sizeof(so_path), sizeof(so_path), "/proc/self/fd/%d", so_fd);

  void* handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(handle, nullptr);
  // 传入合法参数，校验返回值成功
  void* func = dlsym(handle, "GuardCheckFunc");

  gert::Tensor tensor0 = {{{3, 2, 9}, {3, 2, 9}},                      // shape
                          {ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, {}},  // format
                          gert::kOnDeviceHbm,                          // placement
                          ge::DT_FLOAT16,                              // data type
                          (void *)0x0};
  gert::Tensor tensor1 = {{{3, 2, 9}, {3, 2, 9}},                      // shape
                          {ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, {}},  // format
                          gert::kOnDeviceHbm,                          // placement
                          ge::DT_FLOAT16,                              // data type
                          (void *)0x0};
  std::vector<gert::Tensor> inputs;
  inputs.emplace_back(std::move(tensor0));
  inputs.emplace_back(std::move(tensor1));
  char_t reason[1024];
  bool ret = reinterpret_cast<GuardCheckFunc>(func)(inputs.data(), 2, reason, 1024);
  EXPECT_EQ(ret, true);
  // 传入非法参数，校验返回值失败
  inputs[1].MutableOriginShape().SetDim(0, 10);
  ret = reinterpret_cast<GuardCheckFunc>(func)(inputs.data(), 2, reason, 1024);
  EXPECT_EQ(ret, false);
  std::string reason1(reason);
  EXPECT_NE(reason1.find("Check Symbol Check Expression: (s0 == s3) failed"), std::string::npos);
  close(so_fd);
  dlclose(handle);
  dlog_setlevel(0, 3, 0);
}
}
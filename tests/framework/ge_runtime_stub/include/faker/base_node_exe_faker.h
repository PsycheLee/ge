/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_SRC_NODES_FAKER_BASE_NODE_EXE_FAKER_H_
#define AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_SRC_NODES_FAKER_BASE_NODE_EXE_FAKER_H_
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/runtime/kernel_context.h"
#include "graph/node.h"
#include "graph/fast_graph/fast_node.h"

namespace gert {
class BaseNodeExeFaker {
 public:
  ~BaseNodeExeFaker() = default;
  virtual TensorPlacement GetOutPlacement() const = 0;
  virtual ge::graphStatus RunFunc(KernelContext *context) = 0;

  virtual ge::graphStatus OutputCreator(const ge::FastNode *node, KernelContext *context) const;
};
}

#endif  // AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_SRC_NODES_FAKER_BASE_NODE_EXE_FAKER_H_

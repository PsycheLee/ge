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
#define protected public
#include "common/host_resource_center/kernel_bin_manager.h"
#undef private
#undef protected
#include "common/host_resource_center/host_resource_center.h"
#include "common/share_graph.h"

namespace ge {
class KernelBinManagerUT : public testing::Test {};
TEST_F(KernelBinManagerUT, TakeoverResourceSuccess_SimpleGraph) {
  KernelBinManager kernel_bin_manager;
  auto graph = gert::ShareGraph::AicoreGraphTwoAdd();
  auto const_node = graph->FindFirstNodeMatchType("Const");

  for (const auto &node : graph->GetAllNodes()) {
    EXPECT_EQ(kernel_bin_manager.TakeoverResources(node->GetOpDesc()), SUCCESS);
  }

  auto add1 = graph->FindNode("add1");
  EXPECT_NE(add1, nullptr);
  auto add2 = graph->FindNode("add2");
  EXPECT_NE(add2, nullptr);

  // try find resource
  auto host_resource_ptr1 = kernel_bin_manager.GetResource(add1->GetOpDesc(), static_cast<int64_t>(KernelBinType::kTbeKernel));
  EXPECT_NE(host_resource_ptr1, nullptr);
  // check
  auto op_kernel_bin_ptr = dynamic_cast<const OpKernelBin *>(host_resource_ptr1);
  EXPECT_NE(op_kernel_bin_ptr, nullptr);
  EXPECT_EQ(op_kernel_bin_ptr->GetName(), "name");

  EXPECT_EQ(kernel_bin_manager.kernel_bins_.size(), 2);

  std::shared_ptr<HostResource> dummy;
  EXPECT_EQ(kernel_bin_manager.AddResource(add1->GetOpDesc(), static_cast<int64_t>(KernelBinType::kTbeKernel), dummy), SUCCESS);
  EXPECT_EQ(kernel_bin_manager.kernel_bins_.size(), 3);
}

TEST_F(KernelBinManagerUT, TakeoverResourceSuccess_SimpleGraph_GetBinWithAtomic_ReturnNull) {
  KernelBinManager kernel_bin_manager;
  auto graph = gert::ShareGraph::AicoreGraphTwoAdd();
  auto const_node = graph->FindFirstNodeMatchType("Const");

  for (const auto &node : graph->GetAllNodes()) {
    EXPECT_EQ(kernel_bin_manager.TakeoverResources(node->GetOpDesc()), SUCCESS);
  }

  auto add1 = graph->FindNode("add1");
  EXPECT_NE(add1, nullptr);
  // try find resource not exsit
  auto host_resource_ptr1 = kernel_bin_manager.GetResource(add1->GetOpDesc(), static_cast<int64_t>(KernelBinType::kAtomicTbeKernel));
  EXPECT_EQ(host_resource_ptr1, nullptr);

  auto host_resource_ptr2 = kernel_bin_manager.GetResource(add1->GetOpDesc(), static_cast<int64_t>(KernelBinType::kNum));
  EXPECT_EQ(host_resource_ptr2, nullptr);

  auto host_resource_ptr3 = kernel_bin_manager.GetResource(add1->GetOpDesc(), static_cast<int64_t>(KernelBinType::kNum) + 1);
  EXPECT_EQ(host_resource_ptr3, nullptr);
}

TEST_F(KernelBinManagerUT, TakeoverResourceSuccess_SimpleGraph_GetBinWithAtomic_SUCCESS) {
  KernelBinManager kernel_bin_manager;
  auto graph = gert::ShareGraph::BuildAtomicAicoreGraph();

  for (const auto &node : graph->GetAllNodes()) {
    EXPECT_EQ(kernel_bin_manager.TakeoverResources(node->GetOpDesc()), SUCCESS);
  }
  EXPECT_EQ(kernel_bin_manager.kernel_bins_.size(), 2);
  auto trans1_node = graph->FindNode("trans1");
  EXPECT_NE(trans1_node, nullptr);
  // try find resource not exsit
  auto tbe_kernel_ptr = kernel_bin_manager.GetResource(trans1_node->GetOpDesc(), static_cast<int64_t>(KernelBinType::kTbeKernel));
  EXPECT_NE(tbe_kernel_ptr, nullptr);
  auto op_kernel_bin_ptr = dynamic_cast<const OpKernelBin *>(tbe_kernel_ptr);
  EXPECT_NE(op_kernel_bin_ptr, nullptr);
  EXPECT_EQ(op_kernel_bin_ptr->GetName(), "name");

  auto atomic_kernel_ptr = kernel_bin_manager.GetResource(trans1_node->GetOpDesc(), static_cast<int64_t>(KernelBinType::kAtomicTbeKernel));
  EXPECT_NE(atomic_kernel_ptr, nullptr);
  auto atomic_op_kernel_bin_ptr = dynamic_cast<const OpKernelBin *>(atomic_kernel_ptr);
  EXPECT_NE(atomic_op_kernel_bin_ptr, nullptr);
  EXPECT_EQ(atomic_op_kernel_bin_ptr->GetName(), "name");
}
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "analyzer/analyzer.h"
#include "graph/op_desc.h"
#include "graph/utils/graph_utils.h"
#define private public
#define protected public
#include "common/host_resource_center/tiling_resource_manager.h"
#include "common/host_resource_center/host_resource_center.h"
#include "common/host_resource_center/host_resource_manager.h"
#include "common/host_resource_center/host_resource_serializer.h"
#undef private
#undef protected
#include "ge_graph_dsl/graph_dsl.h"
#include "register/op_tiling_info.h"

namespace ge {
class TilingResourceManagerUT : public testing::Test {};

TEST_F(TilingResourceManagerUT, SetGetResource) {
  auto op_desc = std::make_shared<OpDesc>("fake", "fake");
  auto run_info = std::make_shared<optiling::utils::OpRunInfo>();
  auto host_resource = std::dynamic_pointer_cast<HostResource>(std::make_shared<TilingResource>(run_info));
  TilingResourceManager manager;
  ASSERT_EQ(manager.AddResource(op_desc, 0, host_resource), SUCCESS);
  const TilingResource *resource = dynamic_cast<const TilingResource *>(manager.GetResource(op_desc, 0));
  ASSERT_NE(resource, nullptr);
  EXPECT_EQ(resource->GetOpRunInfo().get(), run_info.get());
}

TEST_F(TilingResourceManagerUT, SerializeDeSerialize_Success) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("data0", "Data")->EDGE(0, 0)->NODE("reduce_sum0", "ReduceSum"));
    CHAIN(NODE("data1", "Data")->EDGE(0, 0)->NODE("reduce_sum1", "ReduceSum"));
    CHAIN(NODE("data2", "Data")->EDGE(0, 0)->NODE("reduce_sum2", "ReduceSum"));
    CHAIN(NODE("data3", "Data")->EDGE(0, 0)->NODE("reduce_sum3", "ReduceSum"));
    CHAIN(NODE("data4", "Data")->EDGE(0, 0)->NODE("reduce_sum4", "ReduceSum"));
    CHAIN(
        NODE("reduce_sum0", "ReduceSum")->EDGE(0, 0)->NODE("add0", "Add")->EDGE(0, 0)->NODE("net_output", "NetOutput"));
    CHAIN(NODE("reduce_sum0", "ReduceSum")->EDGE(0, 1)->NODE("add0", "Add"));
    CHAIN(
        NODE("reduce_sum0", "ReduceSum")->EDGE(0, 0)->NODE("add1", "Add")->EDGE(0, 1)->NODE("net_output", "NetOutput"));
    CHAIN(NODE("reduce_sum0", "ReduceSum")->EDGE(0, 1)->NODE("add1", "Add"));
  };
  auto graph = ToComputeGraph(g1);
  std::string tiling_data = "hahahaha";
  std::shared_ptr<optiling::utils::OpRunInfo> reduce_sum_run_info = std::make_shared<optiling::utils::OpRunInfo>();
  reduce_sum_run_info->AddTilingData(tiling_data.data(), tiling_data.size());
  std::shared_ptr<optiling::utils::OpRunInfo> reduce_sum_atomic_run_info =
      std::make_shared<optiling::utils::OpRunInfo>();
  reduce_sum_atomic_run_info->AddTilingData(tiling_data.data(), tiling_data.size());
  std::shared_ptr<optiling::utils::OpRunInfo> add_run_info = std::make_shared<optiling::utils::OpRunInfo>();
  add_run_info->AddTilingData(tiling_data.data(), tiling_data.size());

  for (auto node : graph->GetAllNodesPtr()) {
    if (node->GetType() == "ReduceSum") {
      node->GetOpDescBarePtr()->SetExtAttr(ATTR_NAME_OP_RUN_INFO, reduce_sum_run_info);
      node->GetOpDescBarePtr()->SetExtAttr(ATTR_NAME_ATOMIC_OP_RUN_INFO, reduce_sum_atomic_run_info);
    }
    if (node->GetType() == "Add") {
      node->GetOpDescBarePtr()->SetExtAttr(ATTR_NAME_OP_RUN_INFO, add_run_info);
    }
  }

  // mock add resource
  HostResourceCenter center = HostResourceCenter();
  TilingResourceManager *manager = const_cast<TilingResourceManager *>(
      dynamic_cast<const TilingResourceManager *>(center.GetHostResourceMgr(HostResourceType::kTilingData)));
  ASSERT_NE(manager, nullptr);

  for (auto node : graph->GetAllNodesPtr()) {
    auto op_desc = node->GetOpDesc();
    manager->TakeoverResources(op_desc);
  }

  HostResourceSerializer serializer;
  HostResourcePartition partition;
  partition.total_size_ = 0UL;
  ASSERT_EQ(serializer.SerializeTilingData(center, partition), SUCCESS);
  EXPECT_NE(partition.total_size_, 0UL);
  EXPECT_EQ(partition.total_size_, partition.buffer_.size());

  // unserialize
  for (auto node : graph->GetAllNodesPtr()) {
    auto op_desc = node->GetOpDescBarePtr();
    op_desc->DelExtAttr(ATTR_NAME_OP_RUN_INFO);
    op_desc->DelExtAttr(ATTR_NAME_ATOMIC_OP_RUN_INFO);
  }
  //
  manager->resource_to_keys_.clear();
  manager->key_to_resources_.clear();
  //
  ASSERT_EQ(serializer.DeSerializeTilingData(center, partition.buffer_.data(), partition.total_size_), SUCCESS);

  EXPECT_EQ(manager->resource_to_keys_.size(), 3UL);
  EXPECT_EQ(manager->key_to_resources_.size(), 12UL);
  ASSERT_EQ(serializer.RecoverOpRunInfoToExtAttrs(center, graph), SUCCESS);
}

}  // namespace ge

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
#include "graph/utils/node_utils.h"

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

TEST_F(TilingResourceManagerUT, MultiNodesSerializeDeSerialize_Success) {
  ComputeGraphPtr root_graph = std::make_shared<ComputeGraph>("root_graph");

  std::string tiling_data = "hahahaha";
  std::shared_ptr<optiling::utils::OpRunInfo> reduce_sum_run_info = std::make_shared<optiling::utils::OpRunInfo>();
  reduce_sum_run_info->AddTilingData(tiling_data.data(), tiling_data.size());
  reduce_sum_run_info->SetTilingKey(10U);
  reduce_sum_run_info->SetBlockDim(10U);
  reduce_sum_run_info->SetWorkspaces({1000, 1000});

  std::shared_ptr<optiling::utils::OpRunInfo> reduce_sum_atomic_run_info =
      std::make_shared<optiling::utils::OpRunInfo>();
  reduce_sum_atomic_run_info->AddTilingData(tiling_data.data(), tiling_data.size());
  std::shared_ptr<optiling::utils::OpRunInfo> add_run_info = std::make_shared<optiling::utils::OpRunInfo>();
  add_run_info->AddTilingData(tiling_data.data(), tiling_data.size());
  reduce_sum_atomic_run_info->SetTilingKey(20U);
  reduce_sum_atomic_run_info->SetBlockDim(20U);
  reduce_sum_atomic_run_info->SetWorkspaces({2000, 2000});

  std::shared_ptr<optiling::utils::OpRunInfo> empty_data_run_info = std::make_shared<optiling::utils::OpRunInfo>();
  empty_data_run_info->SetTilingKey(30U);
  empty_data_run_info->SetBlockDim(30U);
  empty_data_run_info->SetWorkspaces({3000, 3000});

  vector<int64_t> empty_id;
  vector<int64_t> true_id;
  for (size_t i = 0UL; i < 1000UL; ++i) {
    OpDescPtr desc = std::make_shared<OpDesc>("reduce" + std::to_string(i), "ReduceSum");
    if (i % 4 == 0) {
      desc->SetExtAttr(ATTR_NAME_OP_RUN_INFO, empty_data_run_info);
      auto node = root_graph->AddNode(desc);
      empty_id.push_back(node->GetOpDesc()->GetId());
    } else {
      desc->SetExtAttr(ATTR_NAME_OP_RUN_INFO, reduce_sum_run_info);
      desc->SetExtAttr(ATTR_NAME_ATOMIC_OP_RUN_INFO, reduce_sum_atomic_run_info);
      auto node = root_graph->AddNode(desc);
      true_id.push_back(node->GetOpDesc()->GetId());
    }
  }

  // mock add resource
  HostResourceCenter center = HostResourceCenter();
  TilingResourceManager *manager = const_cast<TilingResourceManager *>(
      dynamic_cast<const TilingResourceManager *>(center.GetHostResourceMgr(HostResourceType::kTilingData)));
  ASSERT_NE(manager, nullptr);

  for (auto node : root_graph->GetAllNodesPtr()) {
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
  for (auto node : root_graph->GetAllNodesPtr()) {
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
  EXPECT_EQ(manager->key_to_resources_.size(), 1750UL);
  ASSERT_EQ(serializer.RecoverOpRunInfoToExtAttrs(center, root_graph), SUCCESS);

  std::shared_ptr<optiling::utils::OpRunInfo> default_empty;
  {
    auto validate1 = root_graph->FindNode("reduce" + std::to_string(empty_id[0]));
    ASSERT_NE(validate1, nullptr);
    std::shared_ptr<optiling::utils::OpRunInfo> emp1 =
        validate1->GetOpDesc()->TryGetExtAttr(ATTR_NAME_OP_RUN_INFO, default_empty);
    ASSERT_NE(emp1, nullptr);
    EXPECT_EQ(emp1->GetAllTilingData().str(), "");
    EXPECT_EQ(emp1->GetTilingKey(), 30U);
    EXPECT_EQ(emp1->GetBlockDim(), 30U);
    std::vector<int64_t> golden_workspace{3000, 3000};
    EXPECT_EQ(emp1->GetAllWorkspaces(), golden_workspace);
  }

  {
    auto validate2 = root_graph->FindNode("reduce" + std::to_string(true_id[0]));
    ASSERT_NE(validate2, nullptr);

    std::shared_ptr<optiling::utils::OpRunInfo> res1 =
        validate2->GetOpDesc()->TryGetExtAttr(ATTR_NAME_OP_RUN_INFO, default_empty);
    ASSERT_NE(res1, nullptr);
    EXPECT_EQ(res1->GetAllTilingData().str(), "hahahaha");
    EXPECT_EQ(res1->GetTilingKey(), 10U);
    EXPECT_EQ(res1->GetBlockDim(), 10U);
    std::vector<int64_t> golden_workspace{1000, 1000};
    EXPECT_EQ(res1->GetAllWorkspaces(), golden_workspace);

    std::shared_ptr<optiling::utils::OpRunInfo> res2 =
        validate2->GetOpDesc()->TryGetExtAttr(ATTR_NAME_ATOMIC_OP_RUN_INFO, default_empty);
    ASSERT_NE(res2, nullptr);
    EXPECT_EQ(res2->GetAllTilingData().str(), "hahahaha");
    EXPECT_EQ(res2->GetTilingKey(), 20U);
    EXPECT_EQ(res2->GetBlockDim(), 20U);
    std::vector<int64_t> golden_workspace2{2000, 2000};
    EXPECT_EQ(res2->GetAllWorkspaces(), golden_workspace2);
  }
}

}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/asynchronous_base_partitioner.h"
#include "framework/common/debug/log.h"
#include "dflow/compiler/partition/asynchronous_base_cluster.h"
#include "graph/partition/base_partitioner.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
Status AsynchronousBasePartitioner::BuildPartitionSubgraph() {
  for (const auto &cluster : GetSortedUniqueClusters()) {
    auto async_cluster = std::dynamic_pointer_cast<AsynchronousBaseCluster>(cluster);
    GE_CHECK_NOTNULL(async_cluster);
    GE_CHK_STATUS_RET(async_cluster->BuildPartitionSubgraph(), "[Build][SubGraph] of cluster[%zu] failed.",
                      cluster->Id());
  }
  GE_CHK_GRAPH_STATUS_RET(GetRootGraph()->TopologicalSorting(), "[Call][TopologicalSorting] failed, graph:%s.",
                          GetRootGraph()->GetName().c_str());
  return SUCCESS;
}

Status AsynchronousBasePartitioner::Partition() {
  auto &root_graph = GetRootGraph();
  GE_CHECK_NOTNULL(root_graph);
  DumpGraph("Before_" + GetPartitionName());
  GE_CHK_STATUS_RET(root_graph->TopologicalSorting(), "[Call][TopologicalSorting] failed in %s, graph:%s.",
                    GetPartitionName().c_str(), root_graph->GetName().c_str());
  GE_MAKE_GUARD(clean_resource, [this]() { ClearResource(); });
  auto ret = PreProcessGraph();
  if (ret == NOT_CHANGED) {
    GELOGD("Do not need %s partition.", GetPartitionName().c_str());
    GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph, ATTR_NAME_PARALLEL_SHARDED, false),
                   "[Set][Attr] parallel partitioned flag on root graph:%s failed.", root_graph->GetName().c_str());
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(ret, "[Call][PreProcessGraph] failed, ret:%u", ret);
  GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph, ATTR_NAME_PARALLEL_SHARDED, true),
                 "[Set][Attr] parallel partitioned flag on root graph:%s failed.", root_graph->GetName().c_str());
  GE_CHK_STATUS_RET(ret, "[Call][PreProcessGraph] failed, graph:%s.", root_graph->GetName().c_str());
  ret = PartitionImpl();
  if (ret != SUCCESS) {
    REPORT_INNER_ERROR("E19999", "[Call][PartitionImpl] failed in %s, graph:%s.", GetPartitionName().c_str(),
                       root_graph->GetName().c_str());
    GELOGE(FAILED, "[Call][PartitionImpl] failed in %s, graph:%s.", GetPartitionName().c_str(),
           root_graph->GetName().c_str());
    LogDebugString(true);
    return ret;
  }
  LogDebugString(false);
  ret = PostProcessGraph();
  if (ret != SUCCESS) {
    REPORT_INNER_ERROR("E19999", "[Call][PostProcessGraph] failed in %s, graph:%s", GetPartitionName().c_str(),
                       root_graph->GetName().c_str());
    GE_CHK_STATUS_RET(ret, "[Call][PostProcessGraph] failed in %s, ret=%u.", GetPartitionName().c_str(), ret);
    return ret;
  }
  GE_CHK_STATUS_RET(SetGraphId(), "[Call][SetGraphId] failed.");
  DumpGraph("_After_" + GetPartitionName());
  return SUCCESS;
}

Status AsynchronousBasePartitioner::SetGraphId() const {
  for (const auto &cluster : GetSortedUniqueClusters()) {
    if (IsNeedBuildPartitionFrame(*cluster)) {
      // set root graph id to graph
      GE_CHK_STATUS_RET(cluster->SetGraphId(GetRootGraph()->GetGraphID()), "[Call][SetGraphId] failed.");
    }
  }
  return SUCCESS;
}
}  // namespace ge

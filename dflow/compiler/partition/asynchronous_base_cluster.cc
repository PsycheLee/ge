/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/asynchronous_base_cluster.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/partition/base_partitioner.h"
namespace ge {
Status AsynchronousBaseCluster::SetDataIndex() const {
  if (IsData() || IsNetOutput() || IsIndependent()) {
    return SUCCESS;
  }
  GE_CHECK_NOTNULL(GetSubgraph());
  for (auto &node : GetSubgraph()->GetDirectNode()) {
    if (node->GetType() == DATA) {
      int64_t parent_node_index = 0L;
      auto data_op = node->GetOpDesc();
      GE_ASSERT_TRUE(AttrUtils::GetInt(data_op, ATTR_NAME_PARENT_NODE_INDEX, parent_node_index),
                     "[Get][Attr] %s on subgraph data node:%s failed.", ATTR_NAME_PARENT_NODE_INDEX.c_str(),
                     data_op->GetName().c_str());
      GE_ASSERT_TRUE(AttrUtils::SetInt(data_op, ATTR_NAME_INDEX, parent_node_index),
                     "[Set][Attr] %s on subgraph data node:%s failed.", ATTR_NAME_INDEX.c_str(),
                     data_op->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status AsynchronousBaseCluster::BuildPartitionSubgraph() {
  GE_CHK_STATUS_RET(BaseCluster::BuildPartitionSubgraph(), "[Call][BaseCluster::BuildPartitionSubgraph] failed.");
  GE_CHK_STATUS_RET(SetDataIndex(), "[Call][BaseCluster::SetDataIndex] failed.");
  return SUCCESS;
}
}  // namespace ge

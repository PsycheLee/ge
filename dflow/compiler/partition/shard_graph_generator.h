/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_SHARD_GRAPH_MANAGER_H_
#define AIR_COMPILER_PNE_PARTITION_SHARD_GRAPH_MANAGER_H_

#include "graph/manager/graph_manager.h"
namespace ge {
class ShardGraphGenerator {
 public:
  explicit ShardGraphGenerator(GraphManager *graph_manager) : graph_manager_(graph_manager) {};
  ~ShardGraphGenerator() = default;
  Status ShardGraphsToFile(const uint64_t session_id, const char_t *file_path);
  Status ShardGraphs(const uint64_t session_id);
  Status SaveGraphsToPb(const char_t *file_path) const;
 private:
  Status DoShardGraphs(const uint64_t session_id, std::vector<GraphId> &graph_ids, std::set<uint32_t> &unique_ids);
  Status ReplaceGraphsWithShardGraphs(const uint64_t session_id, const std::vector<GraphId> &graph_ids,
                                      std::set<uint32_t> &unique_ids);
  Status ReplaceGraphWithShardGraphs(const GraphNodePtr &graph_node, std::set<uint32_t> &unique_ids) const;
  Status CollectConstantNodes(std::map<ComputeGraphPtr, std::vector<NodePtr>> &graphs_to_constant_nodes) const;
  Status SaveGraphsToFile(const std::string &real_path) const;
  Status DumpShardGraphs() const;
  GraphManager *graph_manager_;
};
}

#endif  // AIR_COMPILER_PNE_PARTITION_SHARD_GRAPH_MANAGER_H_

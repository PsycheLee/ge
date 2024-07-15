/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FFTS_ENGINE_OPTIMIZER_CACHE_OPTIMIZER_CACHE_MANAGEMENT_H_
#define FFTS_ENGINE_OPTIMIZER_CACHE_OPTIMIZER_CACHE_MANAGEMENT_H_
#include "inc/ffts_error_codes.h"
#include "graph/compute_graph.h"

namespace ffts {
const uint32_t kPersistThreshold = 2;
using PartitionToDataNodeMap = std::unordered_map<ge::NodePtr, std::unordered_map<int64_t, ge::NodePtr>>;
class CacheManager {
 public:
  CacheManager();

  ~CacheManager();

  static Status SetCacheOperation(ge::ComputeGraph &graph);

  static void HandleCachePersist(ge::NodePtr &node);

  /* Set Cache persist for all nodes.
   * The following scenario is not supported:
   * ConstA -> FunctionOp -> X(X is a arbitary op),
   * and inside FunctionOp the ConstA mapped as a Data:
   * Data ---> C (thread scope n)
   *      \--> D (thread scope n),
   * In this case, ConstA needs persistent. But Currently,
   * we do not support. */
  static void SetPersistWeightForGraph(ge::ComputeGraph& graph);
  static void CalculatePersistScopeIds(const ge::NodePtr &real_node,
                                       std::unordered_map<uint32_t, uint32_t> &scope_count,
                                       PartitionToDataNodeMap &part_data_maps);
  static void CalculatePersistScopeIdsImpl(const ge::NodePtr &pair_data_node,
                                           std::unordered_map<uint32_t, uint32_t> &scope_count);
  static void CreatDataNodeMapAndFindAcrossSubgraph(const ge::NodePtr &owner_node,
                                                    const ge::OpDescPtr &owner_node_op_desc,
                                                    PartitionToDataNodeMap &part_data_maps,
                                                    const ge::InDataAnchorPtr &in_anchor,
                                                    ge::NodePtr &pair_data_node);
  static void FindDataNodeAcrossMap(PartitionToDataNodeMap &part_data_maps,
                                    const ge::NodePtr &owner_node,
                                    const ge::InDataAnchorPtr &in_anchor,
                                    ge::NodePtr &pair_data_node,
                                    bool &find_data_node);
  /**
  * @ingroup ffts
  * @brief prohibit copy and assign construct
  */
  CacheManager(const CacheManager &) = delete;

  CacheManager &operator=(const CacheManager &) = delete;

 private:
  /* If one weight node has more than one successor which belongs to
   * same thread scope, we consider the weight node needs cache
   * persistent. Set one attribute kCachePersistScopeIds on its OpDesc.
   * kCachePersistScopeIds:
   * A list of thread scope ids which need cache
   * persistent in their SQE. */
  static void SetPersistScopeIds(const ge::NodePtr &node, PartitionToDataNodeMap &part_data_maps);
};

}
#endif // OPTIMIZER_GRAPH_OPTIMIZER_FFTS_PLUS_CACHE_MANAGEMENT_H_

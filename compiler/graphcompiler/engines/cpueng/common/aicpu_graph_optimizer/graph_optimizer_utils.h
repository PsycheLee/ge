/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AICPU_GRAPH_OPTIMIZER_UTILS_H_
#define AICPU_GRAPH_OPTIMIZER_UTILS_H_

#include "external/ge/ge_api_error_codes.h"
#include "graph/compute_graph.h"
#include "graph/ge_local_context.h"
#include "graph/utils/graph_utils.h"
#include "aicpu_ops_kernel_info_store/op_struct.h"
#include "common/sgt_slice_type.h"

namespace aicpu {
class GraphOptimizerUtils {
 public:
  /**
   * Verify PlaceHolder node and End node
   * @param graph Compute graph
   * @return status whether this operation success
   */
  static ge::Status VerifyPldAndEndNode(const ge::ComputeGraph &graph);

  /**
   * dump graph to visual
   * @param graph Compute graph
   * @param suffix, dump option
   */
  static void DumpGraph(ge::ComputeGraph &graph, const std::string &suffix);

  /**
   * Check if ffts plus is supported
   * @param op_desc_ptr op desc ptr
   * @param slice_info_ptr slice info ptr
   * @param sgt_flag ffts support flag
   * @return status whether this operation success
   */
  static ge::Status CheckIsFftsPlus(const ge::OpDescPtr &op_desc_ptr,
                                    ffts::ThreadSliceMapPtr &slice_info_ptr,
                                    bool &sgt_flag);
};

class CacheGraph {
 public:
  /**
   * Generate the graph after inserte CacheUpdate node
   * @param graph Compute graph
   * @return status whether this operation success
   */
  static ge::Status GenerateNoCacheGraph(ge::ComputeGraph &graph);

 private:
  /**
   * Create and insert CacheUpdate op to graph
   * @param src_anchor Src anchor ptr
   * @param dst_anchor Dst anchor ptr
   * @param graph Compute graph
   * @param slice_info_ptr slice info ptr
   * @param sgt_flag ffts+ support flag
   * @return status whether this operation success
   */
  static ge::Status CreateAndInsertCacheUpdate(
      const ge::OutDataAnchorPtr &src_anchor,
      const ge::InDataAnchorPtr &dst_anchor, ge::ComputeGraph &graph,
      const ffts::ThreadSliceMapPtr &slice_info_ptr,
      const bool &sgt_flag);
};

class AutoCastGraph {
 public:
  /**
   * Generate the graph after insert Cast node
   * @param graph Compute graph
   * @param all_op_info store op information
   * @return status whether this operation success
   */
  static ge::Status GenerateAutoCastGraph(ge::ComputeGraph &graph,
                                          const std::map<std::string, OpFullInfo> &all_op_info);

 private:
  /**
   * Insert Cast op for input
   * @param dst_anchor Dst anchor ptr
   * @param graph Compute graph
   * @param dst_type Dst type
   * @param slice_info_ptr slice info ptr
   * @param sgt_flag ffts+ support flag
   * @return status whether this operation success
   */
  static ge::Status InsertCastForInput(
      const ge::InDataAnchorPtr &dst_anchor, ge::ComputeGraph &graph,
      ge::DataType dst_type,
      const ffts::ThreadSliceMapPtr &slice_info_ptr,
      const bool &sgt_flag);

  /**
   * Insert Cast op for output
   * @param src_anchor Src anchor ptr
   * @param graph Compute graph
   * @param src_type Src type
   * @param dst_type Dst type
   * @return status whether this operation success
   */
  static ge::Status InsertCastForOutput(
      const ge::OutDataAnchorPtr &src_anchor, ge::ComputeGraph &graph, ge::DataType src_type, ge::DataType dst_type);

  /**
   * Get framework op original type
   * @param op_desc_ptr OpDesc ptr
   * @param op_type Op type
   * @return status whether this operation success
   */
  static ge::Status GetFrameworkOpType(const ge::OpDescPtr &op_desc_ptr, std::string &op_type);
};

class AutoMemCopyGraph {
 public:
  static ge::Status GenerateMemcpyAsyncNode(ge::ComputeGraph &graph);

 private:
/**
  * Create and insert Memcpy op to graph
  * @param graph Compute graph
  * @param pre_node previous node
  * @param head_flag the begin of subgraph or the end
  * @return status whether this operation success
  */
  static ge::Status InsertMemcpyAsyncNode(ge::ComputeGraph &graph,
                                          const ge::NodePtr pre_node,
                                          bool head_flag);
  /**
  * Create Memcpy op node
  * @param graph Compute graph
  * @param curr_node current node
  * @param head_flag the begin of subgraph or the end
  * @return NodePtr node point
  */
  static ge::NodePtr CreateMemcpyAsyncNode(ge::ComputeGraph &graph,
                                           const ge::NodePtr curr_node,
                                           bool head_flag,
                                           uint32_t index);
  /**
  * Create and insert Memcpy op to graph
  * @param graph Compute graph
  * @param end_node End node
  * @return status whether this operation success
  */
  static ge::Status InsertMemcpyAsyncNodeBeforeEnd(ge::ComputeGraph &graph,
                                                   const ge::NodePtr end_node);
};
}  // namespace aicpu

#endif

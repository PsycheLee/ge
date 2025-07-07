/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_NODE_SLICER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_NODE_SLICER_H_

#include "graph/compute_graph.h"
#include "graph/node.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/local_partition_state.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
class NodeSlicer {
 public:
  NodeSlicer(NodePtr node, const NodeSliceStrategy &slice_info, LocalPartitionState *local_partition_state);
  Status SliceNode();

 private:
  Status PrepareForSlicing();
  Status RecordNodeIoMapping();
  Status IndexSlicedInfos();
  Status CopyNode(const NodePtr &node, const uint32_t sliced_id, NodePtr &copy_node);
  Status UpdateNodeInputs(const NodePtr &sliced_node, const uint32_t sliced_id);
  // -1 means node not sliced, but will insert node after it.
  Status SliceNodeOutputs(const NodePtr &sliced_node, const int32_t sliced_id = -1);
  Status UpdateOutputShapes(const NodePtr &sliced_node, const uint32_t sliced_id);
  Status UpdateOutputForConstOp(const NodePtr &sliced_node, const uint32_t sliced_id);
  Status ParseTensorSlicedShape(const std::map<uint32_t, TensorShapeSlicedInfo> &tensor_shape_sliced_infos,
                                std::map<uint32_t, std::vector<std::vector<DimSlice>>> &tensor_shardings,
                                std::map<uint32_t, bool> &tensors_is_sharded);
  static void UpdateTensorDesc(GeTensorDesc &tensor_desc, const std::vector<DimSlice> &sliced_shape);
  Status LinkControlAnchors(const NodePtr &sliced_node);

  NodePtr orig_node_;
  NodeSliceStrategy node_slice_strategy_;
  LocalPartitionState *partition_state_{nullptr};
  std::string orig_node_name_;
  ComputeGraphPtr orig_graph_{nullptr};
  size_t sliced_num_{0U};

  std::vector<std::vector<std::pair<uint32_t, OutputSlicedRes>>> sliced_info_;
  std::map<uint32_t, std::vector<std::vector<DimSlice>>> tensor_slicing_by_input_;
  std::map<uint32_t, std::vector<std::vector<DimSlice>>> tensor_slicing_by_output_;
  std::map<uint32_t, bool> inputs_is_sliced_;
  std::map<uint32_t, bool> outputs_is_sliced_;
};
}  // namespace tp
}  // namespace ge
#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_NODE_SLICER_H_

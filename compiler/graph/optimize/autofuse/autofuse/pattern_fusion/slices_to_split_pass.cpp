/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "slices_to_split_pass.h"
#include <vector>
#include <map>
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "common/checker.h"
#include "utils/autofuse_utils.h"
#include "operator_reg.h"

namespace ge {
namespace {
constexpr auto kOpTypeSlice = "Slice";
constexpr auto kOpTypeSliceD = "SliceD";
constexpr const char *kOpTypeSplitV = "SplitV";

struct SliceInfo {
  NodePtr slice_node;
  std::vector<int64_t> offsets;
  std::vector<int64_t> sizes;
  int64_t split_dim = -1;
  int64_t start = 0;
  int64_t end = 0;
};

bool IsSliceNode(const NodePtr &node) {
  return node != nullptr &&
         (node->GetType() == kOpTypeSlice || node->GetType() == kOpTypeSliceD);
}

bool GetSliceInfo(const NodePtr &slice_node, SliceInfo &info) {
  info.slice_node = slice_node;
  if (AutofuseUtils::GetListIntByInputOrAttr(slice_node, info.offsets, "offsets", "offsets") != SUCCESS) {
    GELOGD("Failed to get offsets from slice node: %s", slice_node->GetNamePtr());
    return false;
  }

  if (AutofuseUtils::GetListIntByInputOrAttr(slice_node, info.sizes, "size", "size") != SUCCESS) {
    GELOGD("Failed to get sizes from slice node: %s", slice_node->GetNamePtr());
    return false;
  }

  if (info.offsets.size() != info.sizes.size()) {
    GELOGE(FAILED, "Offsets and sizes size mismatch for slice: %s", slice_node->GetNamePtr());
    return false;
  }

  return true;
}

// Find the dimension along which slices vary, and sort slices by that dimension
bool FindSplitDimAndSort(const std::vector<SliceInfo> &slices, int64_t &split_dim,
                         std::vector<SliceInfo> &sorted_slices) {
  if (slices.empty()) {
    return false;
  }

  auto rank = slices[0].offsets.size();
  split_dim = -1;
  // Look for a dimension where offsets vary but all other dimensions are identical
  for (size_t dim = 0UL; dim < rank; ++dim) {
    bool all_same_in_other_dims = true;
    for (const auto &slice: slices) {
      for (size_t d = 0UL; d < rank; ++d) {
        if (d == dim) {
          continue;
        }
        // 对于非 split 维度，检查 offset 是否为 0
        // 检查 size 是否相同，或者有一个是 -1（都表示取全部）
        bool size_matches = (slice.sizes[d] == slices[0].sizes[d]) ||
                            (slice.sizes[d] == -1 || slices[0].sizes[d] == -1);
        if (slice.offsets[d] != 0 || !size_matches) {
          all_same_in_other_dims = false;
          break;
        }
      }
      if (!all_same_in_other_dims) {
        break;
      }
    }

    if (all_same_in_other_dims) {
      split_dim = static_cast<int64_t>(dim);
      break;
    }
  }

  if (split_dim < 0) {
    return false;
  }

  // Sort slices by offset along the split dimension
  sorted_slices = slices;
  std::sort(sorted_slices.begin(), sorted_slices.end(),
            [split_dim](const SliceInfo &a, const SliceInfo &b) {
              return a.offsets[split_dim] < b.offsets[split_dim];
            });

  return true;
}

bool CheckContinuity(std::vector<SliceInfo> &slices, int64_t split_dim, const NodePtr &input_node) {
  // 获取输入张量在 split_dim 维度的实际大小
  int64_t dim_size = -1;
  if (input_node != nullptr && input_node->GetOpDesc() != nullptr) {
    auto input_desc = input_node->GetOpDesc()->GetOutputDesc(0);
    if (input_desc.GetShape().GetDimNum() > static_cast<size_t>(split_dim)) {
      dim_size = input_desc.GetShape().GetDim(split_dim);
    }
  }

  // 动态shape场景不做转换
  if (dim_size < 0) {
    GELOGD("Input node %s has unknown shape (dim_size=%ld), skip SlicesToSplit transformation",
           input_node != nullptr ? input_node->GetNamePtr() : "nullptr", dim_size);
    return false;
  }

  for (size_t i = 0UL; i < slices.size(); ++i) {
    slices[i].split_dim = split_dim;
    slices[i].start = slices[i].offsets[split_dim];

    // 处理 size=-1 的情况：size=-1 表示取从 offset 到该维度末尾的所有元素
    if (slices[i].sizes[split_dim] == -1) {
      if (dim_size < 0) {
        GELOGD("Cannot determine actual size for slice with size=-1, dim_size=%ld", dim_size);
        return false;
      }
      slices[i].end = dim_size;
    } else {
      slices[i].end = slices[i].start + slices[i].sizes[split_dim];
    }

    if (i > 0UL && slices[i].start != slices[i - 1].end) {
      GELOGD("Slices are not continuous: %ld != %ld", slices[i].start, slices[i - 1].end);
      return false;
    }
  }

  // 验证 slices 是否覆盖整个维度（从 0 到 dim_size）
  if (slices.front().start != 0) {
    GELOGD("Slices do not start from 0: start=%ld", slices.front().start);
    return false;
  }
  if (slices.back().end != dim_size) {
    GELOGD("Slices do not cover the entire dimension: end=%ld, dim_size=%ld",
           slices.back().end, dim_size);
    return false;
  }

  return true;
}

NodePtr CreateConstNode(const ComputeGraphPtr &graph,
                        const std::vector<int64_t> &data, bool is_scalar) {
  GeShape shape(is_scalar ? std::vector<int64_t>{} : std::vector<int64_t>{static_cast<int64_t>(data.size())});
  GeTensorDesc tensor_desc(shape, FORMAT_ND, DT_INT64);
  tensor_desc.SetOriginShape(shape);
  tensor_desc.SetOriginDataType(DT_INT64);
  tensor_desc.SetOriginFormat(FORMAT_ND);

  auto tensor = std::make_shared<GeTensor>(tensor_desc);
  const int64_t *data_ptr = is_scalar ? &data[0] : data.data();
  size_t data_size = is_scalar ? sizeof(int64_t) : sizeof(int64_t) * data.size();
  tensor->SetData(reinterpret_cast<const uint8_t *>(data_ptr), data_size);

  const auto op_desc = ge::OpDescUtils::CreateConstOpZeroCopy(tensor);
  GE_ASSERT_NOTNULL(op_desc);
  return graph->AddNode(op_desc);
}

NodePtr CreateSplitNode(const ComputeGraphPtr &graph, const NodePtr &input_node,
                        const std::vector<SliceInfo> &slices, int64_t split_dim) {
  const std::string split_name = "SlicesToSplit_" + input_node->GetName();
  auto op = ge::OperatorFactory::CreateOperator(split_name.c_str(), kOpTypeSplitV);
  op.DynamicOutputRegister("y", static_cast<uint32_t>(slices.size()));
  op.BreakConnect();
  op.SetAttr("num_split", static_cast<int32_t>(slices.size()));

  const auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  auto split_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(split_node);

  // Connect input edge
  auto ret = GraphUtils::AddEdge(input_node->GetOutDataAnchor(0), split_node->GetInDataAnchor(0));
  if (ret != GRAPH_SUCCESS) {
    GELOGW("Failed to add edge from input to split");
    return nullptr;
  }

  // Create and connect size_splits const node
  std::vector<int64_t> size_splits;
  for (const auto &slice: slices) {
    // 使用 end - start 计算实际大小，支持 size=-1 的情况
    size_splits.push_back(slice.end - slice.start);
  }
  auto size_splits_const = CreateConstNode(graph, size_splits, false);
  if (size_splits_const == nullptr) {
    GELOGW("Failed to create size_splits const node");
    return nullptr;
  }
  ret = GraphUtils::AddEdge(size_splits_const->GetOutDataAnchor(0), split_node->GetInDataAnchor(1));
  if (ret != GRAPH_SUCCESS) {
    GELOGW("Failed to add edge from size_splits to split");
    return nullptr;
  }

  // Create and connect split_dim const node
  auto split_dim_const = CreateConstNode(graph, "SplitDim_" + split_name, {split_dim}, true);
  if (split_dim_const == nullptr) {
    GELOGW("Failed to create split_dim const node");
    return nullptr;
  }
  ret = GraphUtils::AddEdge(split_dim_const->GetOutDataAnchor(0), split_node->GetInDataAnchor(2));
  if (ret != GRAPH_SUCCESS) {
    GELOGW("Failed to add edge from split_dim to split");
    return nullptr;
  }

  // Setup input and output descriptions
  auto split_op_desc = split_node->GetOpDesc();
  GE_ASSERT_NOTNULL(split_op_desc);

  split_op_desc->UpdateInputDesc(0, input_node->GetOpDesc()->GetOutputDesc(0));
  split_op_desc->UpdateInputDesc(1, size_splits_const->GetOpDesc()->GetOutputDesc(0));
  split_op_desc->UpdateInputDesc(2, split_dim_const->GetOpDesc()->GetOutputDesc(0));
  split_op_desc->SetIsInputConst({false, true, true});

  for (size_t i = 0; i < slices.size(); ++i) {
    const auto &slice_output_desc = slices[i].slice_node->GetOpDesc()->GetOutputDesc(0);
    if (split_op_desc->UpdateOutputDesc(i, slice_output_desc) != GRAPH_SUCCESS) {
      GELOGW("Failed to update output desc for split output %zu", i);
      return nullptr;
    }
  }

  GELOGI("Created split node: %s with %zu outputs, split_dim=%ld",
         split_name.c_str(), slices.size(), split_dim);

  return split_node;
}

graphStatus ReplaceSlicesWithSplit(const ComputeGraphPtr &graph,
                                   const std::vector<SliceInfo> &slices,
                                   const NodePtr &input_node, int64_t split_dim) {
  auto split_node = CreateSplitNode(graph, input_node, slices, split_dim);
  if (split_node == nullptr) {
    GELOGW("Failed to create split node");
    return GRAPH_FAILED;
  }

  // Reconnect edges: remove old slice edges and add new split edges
  std::vector<std::pair<OutDataAnchorPtr, InDataAnchorPtr> > edges_to_add;

  for (size_t i = 0; i < slices.size(); ++i) {
    const auto &slice = slices[i];
    for (const auto &out_anchor: slice.slice_node->GetAllOutDataAnchors()) {
      for (const auto &in_anchor: out_anchor->GetPeerInDataAnchors()) {
        edges_to_add.push_back({split_node->GetOutDataAnchor(i), in_anchor});
        GraphUtils::RemoveEdge(out_anchor, in_anchor);
      }
    }
  }

  for (const auto &edge: edges_to_add) {
    auto ret = GraphUtils::AddEdge(edge.first, edge.second);
    if (ret != GRAPH_SUCCESS) {
      GELOGW("Failed to add edge from split to user");
      return ret;
    }
  }

  // Remove old slice nodes
  for (const auto &slice: slices) {
    NodeUtils::UnlinkAll(*slice.slice_node);
    if (graph->RemoveNode(slice.slice_node) != GRAPH_SUCCESS) {
      GELOGW("Failed to remove slice node: %s", slice.slice_node->GetName().c_str());
    }
  }

  GELOGI("Successfully replaced %zu slices with split node: %s",
         slices.size(), split_node->GetName().c_str());

  return GRAPH_SUCCESS;
}
} // namespace

graphStatus SlicesToSplitPass::Run(const ComputeGraphPtr &graph, bool &changed) const {
  GE_CHECK_NOTNULL(graph);

  // Group slices by their input node
  std::map<NodePtr, std::vector<SliceInfo> > input_to_slices;
  for (const auto &node: graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (!IsSliceNode(node)) {
      continue;
    }

    SliceInfo info;
    if (!GetSliceInfo(node, info)) {
      GELOGD("Failed to get slice info from node: %s, skip", node->GetNamePtr());
      continue;
    }

    auto input_node = NodeUtils::GetInDataNodeByIndex(*node, 0);
    if (input_node != nullptr) {
      input_to_slices[input_node].push_back(info);
    }
  }

  // Process each group of slices
  uint32_t replaced_count = 0U;
  for (auto &entry: input_to_slices) {
    auto &slices = entry.second;
    if (slices.size() < 2UL) {
      // TODO threshold
      continue;
    }

    int64_t split_dim = -1;
    std::vector<SliceInfo> sorted_slices;
    if (!FindSplitDimAndSort(slices, split_dim, sorted_slices)) {
      GELOGD("Failed to find split dim for input: %s", entry.first->GetNamePtr());
      continue;
    }

    if (!CheckContinuity(sorted_slices, split_dim, entry.first)) {
      GELOGD("Slices are not continuous for input: %s", entry.first->GetNamePtr());
      continue;
    }

    if (ReplaceSlicesWithSplit(graph, sorted_slices, entry.first, split_dim) == GRAPH_SUCCESS) {
      replaced_count++;
    }
  }

  if (replaced_count > 0) {
    GELOGI("Replaced %u groups of slices with split nodes", replaced_count);
    changed = true;
  }

  return GRAPH_SUCCESS;
}
} // namespace ge

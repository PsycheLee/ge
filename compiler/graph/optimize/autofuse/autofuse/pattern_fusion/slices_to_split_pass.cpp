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
constexpr const char* kOpTypeSplitV = "SplitV";

struct SliceInfo {
  NodePtr slice_node;
  std::vector<int64_t> offsets;
  std::vector<int64_t> sizes;
  int64_t split_dim;
  int64_t start;
  int64_t end;
};

// ==================== 判断和获取信息 ====================

bool IsSliceNode(const NodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  const auto &type = node->GetType();
  return type == kOpTypeSlice || type == kOpTypeSliceD;
}

bool GetSliceInfo(const NodePtr &slice_node, SliceInfo &info) {
  info.slice_node = slice_node;

  if (AutofuseUtils::GetListIntByInputOrAttr(slice_node, info.offsets, "offsets", "offsets") != GRAPH_SUCCESS) {
    GELOGD("Failed to get offsets from slice node: %s", slice_node->GetName().c_str());
    return false;
  }

  if (AutofuseUtils::GetListIntByInputOrAttr(slice_node, info.sizes, "size", "size") != GRAPH_SUCCESS) {
    GELOGD("Failed to get sizes from slice node: %s", slice_node->GetName().c_str());
    return false;
  }

  if (info.offsets.size() != info.sizes.size()) {
    GELOGD("Offsets and sizes size mismatch for slice: %s", slice_node->GetName().c_str());
    return false;
  }

  return true;
}

// ==================== 分析和验证 ====================

bool FindSplitDimAndSort(const std::vector<SliceInfo> &slices, int64_t &split_dim,
                         std::vector<SliceInfo> &sorted_slices) {
  if (slices.empty()) {
    return false;
  }

  split_dim = -1;
  auto rank = slices[0].offsets.size();

  for (size_t dim = 0; dim < rank; ++dim) {
    bool all_same_in_other_dims = true;
    for (const auto &slice : slices) {
      for (size_t d = 0; d < rank; ++d) {
        if (d == dim) continue;
        if (slice.offsets[d] != 0 || slice.sizes[d] != slices[0].sizes[d]) {
          all_same_in_other_dims = false;
          break;
        }
      }
      if (!all_same_in_other_dims) break;
    }

    if (all_same_in_other_dims) {
      split_dim = static_cast<int64_t>(dim);
      break;
    }
  }

  if (split_dim < 0) {
    return false;
  }

  sorted_slices = slices;
  std::sort(sorted_slices.begin(), sorted_slices.end(),
            [split_dim](const SliceInfo &a, const SliceInfo &b) {
              return a.offsets[split_dim] < b.offsets[split_dim];
            });

  return true;
}

bool CheckContinuity(std::vector<SliceInfo> &sorted_slices, int64_t split_dim) {
  for (size_t i = 0; i < sorted_slices.size(); ++i) {
    sorted_slices[i].split_dim = split_dim;
    sorted_slices[i].start = sorted_slices[i].offsets[split_dim];
    sorted_slices[i].end = sorted_slices[i].start + sorted_slices[i].sizes[split_dim];

    if (i > 0 && sorted_slices[i].start != sorted_slices[i - 1].end) {
      GELOGD("Slices are not continuous: %ld != %ld",
             sorted_slices[i].start, sorted_slices[i - 1].end);
      return false;
    }
  }
  return true;
}

// ==================== 创建 Const 节点 ====================

NodePtr CreateConstNode(const ComputeGraphPtr &graph, const std::string &name,
                        const std::vector<int64_t> &data, bool is_scalar) {
  GeShape shape(is_scalar ? std::vector<int64_t>{} : std::vector<int64_t>{static_cast<int64_t>(data.size())});
  GeTensorDesc tensor_desc(shape, FORMAT_ND, DT_INT64);
  tensor_desc.SetOriginShape(shape);
  tensor_desc.SetOriginDataType(DT_INT64);
  tensor_desc.SetOriginFormat(FORMAT_ND);

  auto tensor = std::make_shared<GeTensor>(tensor_desc);
  size_t data_size = is_scalar ? sizeof(int64_t) : sizeof(int64_t) * data.size();
  tensor->SetData(reinterpret_cast<const uint8_t *>(is_scalar ? data.data() : &data[0]), data_size);

  const auto op_desc = ge::OpDescUtils::CreateConstOpZeroCopy(tensor);
  GE_ASSERT_NOTNULL(op_desc);
  return graph->AddNode(op_desc);
}

NodePtr CreateSizeSplitsConstNode(const ComputeGraphPtr &graph, const std::vector<int64_t> &size_splits) {
  const std::string name = "SizeSplits_" + std::to_string(graph->GetAllNodes().size());
  return CreateConstNode(graph, name, size_splits, false);
}

NodePtr CreateSplitDimConstNode(const ComputeGraphPtr &graph, int64_t split_dim) {
  const std::string name = "SplitDim_" + std::to_string(graph->GetAllNodes().size());
  return CreateConstNode(graph, name, {split_dim}, true);
}

// ==================== 创建和配置 Split 节点 ====================

graphStatus SetupSplitInputDescs(const NodePtr &split_node, const NodePtr &input_node,
                                  const NodePtr &size_splits_const, const NodePtr &split_dim_const) {
  auto split_op_desc = split_node->GetOpDesc();
  GE_ASSERT_NOTNULL(split_op_desc);

  const auto input_desc_x = input_node->GetOpDesc()->GetOutputDesc(0);
  GE_ASSERT_GRAPH_SUCCESS(split_op_desc->UpdateInputDesc(0, input_desc_x));

  const auto size_splits_desc = size_splits_const->GetOpDesc()->GetOutputDesc(0);
  GE_ASSERT_GRAPH_SUCCESS(split_op_desc->UpdateInputDesc(1, size_splits_desc));

  const auto split_dim_desc = split_dim_const->GetOpDesc()->GetOutputDesc(0);
  GE_ASSERT_GRAPH_SUCCESS(split_op_desc->UpdateInputDesc(2, split_dim_desc));

  split_op_desc->SetIsInputConst({false, true, true});
  return GRAPH_SUCCESS;
}

graphStatus SetupSplitOutputDescs(const NodePtr &split_node, const std::vector<SliceInfo> &slices) {
  auto split_op_desc = split_node->GetOpDesc();
  GE_ASSERT_NOTNULL(split_op_desc);

  for (size_t i = 0; i < slices.size(); ++i) {
    const auto &slice_output_desc = slices[i].slice_node->GetOpDesc()->GetOutputDesc(0);
    auto ret = split_op_desc->UpdateOutputDesc(i, slice_output_desc);
    if (ret != GRAPH_SUCCESS) {
      GELOGW("Failed to update output desc for split output %zu", i);
      return ret;
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus ConnectSplitInputs(const ComputeGraphPtr &graph, const NodePtr &split_node,
                                const NodePtr &input_node, const std::vector<int64_t> &size_splits,
                                int64_t split_dim) {
  auto ret = GraphUtils::AddEdge(input_node->GetOutDataAnchor(0), split_node->GetInDataAnchor(0));
  if (ret != GRAPH_SUCCESS) {
    GELOGW("Failed to add edge from input to split");
    return ret;
  }

  auto size_splits_const = CreateSizeSplitsConstNode(graph, size_splits);
  if (size_splits_const == nullptr) {
    GELOGW("Failed to create size_splits const node");
    return GRAPH_FAILED;
  }

  ret = GraphUtils::AddEdge(size_splits_const->GetOutDataAnchor(0), split_node->GetInDataAnchor(1));
  if (ret != GRAPH_SUCCESS) {
    GELOGW("Failed to add edge from size_splits to split");
    return ret;
  }

  auto split_dim_const = CreateSplitDimConstNode(graph, split_dim);
  if (split_dim_const == nullptr) {
    GELOGW("Failed to create split_dim const node");
    return GRAPH_FAILED;
  }

  ret = GraphUtils::AddEdge(split_dim_const->GetOutDataAnchor(0), split_node->GetInDataAnchor(2));
  if (ret != GRAPH_SUCCESS) {
    GELOGW("Failed to add edge from split_dim to split");
    return ret;
  }

  return SetupSplitInputDescs(split_node, input_node, size_splits_const, split_dim_const);
}

NodePtr CreateSplitNode(const ComputeGraphPtr &graph, const NodePtr &input_node,
                        const std::vector<SliceInfo> &slices, int64_t split_dim) {
  const std::string split_name = "SlicesToSplit_" + input_node->GetName();
  const std::string node_type = kOpTypeSplitV;
  auto op = ge::OperatorFactory::CreateOperator(split_name.c_str(), node_type.c_str());
  op.DynamicOutputRegister("y", static_cast<uint32_t>(slices.size()));
  op.BreakConnect();
  op.SetAttr("num_split", static_cast<int32_t>(slices.size()));

  const auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  auto split_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(split_node);

  std::vector<int64_t> size_splits;
  for (const auto &slice : slices) {
    size_splits.push_back(slice.sizes[split_dim]);
  }

  auto ret = ConnectSplitInputs(graph, split_node, input_node, size_splits, split_dim);
  if (ret != GRAPH_SUCCESS) {
    GELOGW("Failed to connect split inputs");
    return nullptr;
  }

  ret = SetupSplitOutputDescs(split_node, slices);
  if (ret != GRAPH_SUCCESS) {
    GELOGW("Failed to setup split output descs");
    return nullptr;
  }

  GELOGI("Created split node: %s with %zu outputs, split_dim=%ld",
         split_name.c_str(), slices.size(), split_dim);

  return split_node;
}

// ==================== 替换 Slice 为 Split ====================

graphStatus ReplaceSlicesWithSplit(const ComputeGraphPtr &graph,
                                   const std::vector<SliceInfo> &slices,
                                   const NodePtr &input_node, int64_t split_dim) {
  auto split_node = CreateSplitNode(graph, input_node, slices, split_dim);
  if (split_node == nullptr) {
    GELOGW("Failed to create split node");
    return GRAPH_FAILED;
  }

  // 先收集所有需要重新连接的边，避免重复连接
  std::vector<OutDataAnchorPtr> out_anchors_to_remove;
  std::vector<std::pair<OutDataAnchorPtr, InDataAnchorPtr>> edges_to_add;

  for (size_t i = 0; i < slices.size(); ++i) {
    const auto &slice = slices[i];
    for (const auto &out_anchor : slice.slice_node->GetAllOutDataAnchors()) {
      for (const auto &in_anchor : out_anchor->GetPeerInDataAnchors()) {
        edges_to_add.push_back({split_node->GetOutDataAnchor(i), in_anchor});
        out_anchors_to_remove.push_back(out_anchor);
      }
    }
  }

  // 移除旧的边
  for (const auto &out_anchor : out_anchors_to_remove) {
    auto peer_in_anchors = out_anchor->GetPeerInDataAnchors();
    for (const auto &in_anchor : peer_in_anchors) {
      GraphUtils::RemoveEdge(out_anchor, in_anchor);
    }
  }

  // 添加新的边
  for (const auto &[out_anchor, in_anchor] : edges_to_add) {
    auto ret = GraphUtils::AddEdge(out_anchor, in_anchor);
    if (ret != GRAPH_SUCCESS) {
      GELOGW("Failed to add edge from split to user");
      return ret;
    }
  }

  // 删除旧的 slice 节点
  for (const auto &slice : slices) {
    NodeUtils::UnlinkAll(*slice.slice_node);
    if (graph->RemoveNode(slice.slice_node) != GRAPH_SUCCESS) {
      GELOGW("Failed to remove slice node: %s", slice.slice_node->GetName().c_str());
    }
  }

  GELOGI("Successfully replaced %zu slices with split node: %s",
         slices.size(), split_node->GetName().c_str());

  return GRAPH_SUCCESS;
}

}  // namespace

graphStatus SlicesToSplitPass::Run(const ComputeGraphPtr &graph) const {
  if (graph == nullptr) {
    return GRAPH_SUCCESS;
  }

  std::map<NodePtr, std::vector<SliceInfo>> input_to_slices;

  for (const auto &node : graph->GetAllNodes()) {
    if (!IsSliceNode(node)) {
      continue;
    }

    SliceInfo info;
    if (!GetSliceInfo(node, info)) {
      continue;
    }

    auto input_node = NodeUtils::GetInDataNodeByIndex(*node, 0);
    if (input_node == nullptr) {
      continue;
    }

    input_to_slices[input_node].push_back(info);
  }

  uint32_t replaced_count = 0;
  for (auto &entry : input_to_slices) {
    auto &slices = entry.second;
    if (slices.size() < 2) {
      continue;
    }

    int64_t split_dim = -1;
    std::vector<SliceInfo> sorted_slices;

    if (!FindSplitDimAndSort(slices, split_dim, sorted_slices)) {
      GELOGD("Failed to find split dim for input: %s", entry.first->GetName().c_str());
      continue;
    }

    if (!CheckContinuity(sorted_slices, split_dim)) {
      GELOGD("Slices are not continuous for input: %s", entry.first->GetName().c_str());
      continue;
    }

    auto ret = ReplaceSlicesWithSplit(graph, sorted_slices, entry.first, split_dim);
    if (ret == GRAPH_SUCCESS) {
      replaced_count++;
    }
  }

  if (replaced_count > 0) {
    GELOGI("Replaced %u groups of slices with split nodes", replaced_count);
  }

  return GRAPH_SUCCESS;
}

}  // namespace ge

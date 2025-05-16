/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_OPTIMIZE_TRANSPOSE_COUNT_H
#define AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_OPTIMIZE_TRANSPOSE_COUNT_H

#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "post_process/post_process_util.h"
#include "adaption_complete_node_attrs.h"

namespace ge {
namespace asc_adapt {
inline Status DelAllTrnasposeNode(AscGraph &asc_graph) {
  for (const auto &node : asc_graph.GetAllNodes()) {
    if (CheckNodeType(node, kTransposeType) || CheckNodeType(node, kBroadcastType)) {
      GE_ASSERT_SUCCESS(asc_adapt::DelNode(asc_graph, node));
    }
  }
  return SUCCESS;
}

inline Status PreCompleteAttrs(AscGraph &asc_graph) {
  const auto graph_attr = AscGraphUtils::GetComputeGraph(asc_graph)->GetAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  std::vector<int64_t> graph_axis;
  std::vector<ge::Expression> graph_axis_size;
  for (const auto &axis_info : graph_attr->axis) {
    graph_axis.push_back(axis_info->id);
    graph_axis_size.push_back(axis_info->size);
  }
  const string s_axis = AutofuseUtils::VectorToStr(graph_axis);
  GELOGI("graph axis: %s in graph %s.", s_axis.c_str(), asc_graph.GetName().c_str());
  for (const auto &node : asc_graph.GetAllNodes()) {
    if (CheckNodeType(node, kOutputType) || CheckNodeType(node, kScalarType)) {
      continue;
    }
    const auto node_opdesc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(node_opdesc);
    const auto output_tensor_desc = node_opdesc->MutableOutputDesc(0);
    GE_ASSERT_NOTNULL(output_tensor_desc);
    auto output_attr = output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
    GE_ASSERT_NOTNULL(output_attr);
    if (output_attr->axis.empty()) {
      // 空轴信息节点放到补轴处理
      continue;
    }
    // 非空轴信息节点需要预补轴之后再做transpose优化
    GE_ASSERT_SUCCESS(asc_adapt::UpdateTensorAttrsIfNotEmpty(node, graph_axis, graph_axis_size, output_attr));
  }
  return SUCCESS;
}

inline Status FindLoopAxesForLoadStore(AscGraph &asc_graph, std::vector<std::vector<int64_t>> &all_loop_axes) {
  for (const auto &node : asc_graph.GetAllNodes()) {
    if (node->GetType() == kDataType) {
      auto &data_node = node;
      const auto data_node_opdesc = data_node->GetOpDesc();
      GE_ASSERT_NOTNULL(data_node_opdesc);
      const auto data_output_tensor_desc = data_node_opdesc->MutableOutputDesc(0);
      GE_ASSERT_NOTNULL(data_output_tensor_desc);
      auto data_output_attr = data_output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
      GE_ASSERT_NOTNULL(data_output_attr);
      all_loop_axes.push_back(data_output_attr->axis);
    }
  }
  return SUCCESS;
}

inline Status DeduplicateVector(const std::vector<std::vector<int64_t>> &in_vector,
                                std::vector<std::vector<int64_t>> &out_vector) {
  std::unordered_set<std::string> unique_set;  // 用于存储唯一标识
  for (const auto &tmp_vector : in_vector) {
    std::string key = AutofuseUtils::VectorToStr(tmp_vector);  // 将当前 tmp_vector 转换为字符串
    if (unique_set.find(key) == unique_set.end()) {
      unique_set.insert(key);
      out_vector.push_back(tmp_vector);
    }
  }
  return SUCCESS;
}

inline Status FindUniqueLoopAxesForLoadStore(AscGraph &asc_graph, std::vector<std::vector<int64_t>> &unique_loop_axes) {
  std::vector<std::vector<int64_t>> all_loop_axes;
  GE_ASSERT_SUCCESS(FindLoopAxesForLoadStore(asc_graph, all_loop_axes));
  GE_ASSERT_SUCCESS(DeduplicateVector(all_loop_axes, unique_loop_axes));
  for (size_t i = 0; i < unique_loop_axes.size(); ++i) {
    GELOGI("find unique loop axes %u: %s, in graph %s.", i, AutofuseUtils::VectorToStr(unique_loop_axes[i]).c_str(),
           asc_graph.GetName().c_str());
  }
  return SUCCESS;
}

inline Status CountExpectedTransposesForLoad(const NodePtr &load_peer_out_node,
                                             const std::vector<std::vector<int64_t>> &unique_loop_axes,
                                             std::vector<std::pair<int64_t, int64_t>> &load_store_transpose_cnt) {
  const auto load_peer_out_node_opdesc = load_peer_out_node->GetOpDesc();
  GE_ASSERT_NOTNULL(load_peer_out_node_opdesc);
  const auto load_peer_out_output_tensor_desc = load_peer_out_node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(load_peer_out_output_tensor_desc);
  auto load_peer_out_output_attr = load_peer_out_output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(load_peer_out_output_attr);
  for (size_t i = 0; i < unique_loop_axes.size(); ++i) {
    int64_t swap_count = 0;
    std::vector<std::pair<int64_t, int64_t>> swaps = {};
    GE_ASSERT_SUCCESS(BackendUtils::MinSwapCount(load_peer_out_output_attr->axis, unique_loop_axes[i], swap_count, swaps));
    load_store_transpose_cnt[i].first += swap_count;
  }
  return SUCCESS;
}

inline Status CountExpectedTransposesForStore(const NodePtr &store_node,
                                         const std::vector<std::vector<int64_t>> &unique_loop_axes,
                                         std::vector<std::pair<int64_t, int64_t>> &load_store_transpose_cnt) {
  const auto store_node_opdesc = store_node->GetOpDesc();
  GE_ASSERT_NOTNULL(store_node_opdesc);
  const auto store_output_tensor_desc = store_node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(store_output_tensor_desc);
  auto store_output_attr = store_output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(store_output_attr);
  for (size_t i = 0; i < unique_loop_axes.size(); ++i) {
    int64_t swap_count = 0;
    std::vector<std::pair<int64_t, int64_t>> swaps = {};
    // store统计的是把前面load变成unique_loop_axes后，再变回store的axis需要插入的transpose数量
    GE_ASSERT_SUCCESS(BackendUtils::MinSwapCount(unique_loop_axes[i], store_output_attr->axis, swap_count, swaps));
    load_store_transpose_cnt[i].second += swap_count;
  }
  return SUCCESS;
}

inline Status CountExpectedTransposesForLoopAxis(AscGraph &asc_graph,
                                                 const std::vector<std::vector<int64_t>> &unique_loop_axes,
                                                 std::vector<std::pair<int64_t, int64_t>> &load_store_transpose_cnt) {
  for (const auto &node : asc_graph.GetAllNodes()) {
    if (node->GetType() == kLoadType) {
      // 不需要考虑load前面的data节点输出多引用，因为反推都是在load节点后面加view节点，多以引用也是在各自的引用分支加view节点
      NodePtr peer_out_node;
      GE_ASSERT_SUCCESS(asc_adapt::GetPeerOutNode(node, peer_out_node, 0));
      if (peer_out_node->GetType() != kDataType) {
        // 注意前面非data的中间load不需要做统计（相当于transpose前移或者后移）
        GELOGD("node %s %s, peer out node is %s %s,not data ,in graph %s, don't count transpose.",
               node->GetName().c_str(), node->GetType().c_str(), peer_out_node->GetName().c_str(),
               peer_out_node->GetType().c_str(), asc_graph.GetName().c_str());
        continue;
      }
      GE_ASSERT_SUCCESS(CountExpectedTransposesForLoad(peer_out_node, unique_loop_axes, load_store_transpose_cnt));
    } else if (node->GetType() == kStoreType) {
      GE_ASSERT_SUCCESS(CountExpectedTransposesForStore(node, unique_loop_axes, load_store_transpose_cnt));
    }
  }
  return SUCCESS;
}

inline Status FindOptimalTransposeCount(const std::vector<std::pair<int64_t, int64_t>> &load_store_transpose_cnt, size_t &min_index) {
  GE_ASSERT_TRUE(!load_store_transpose_cnt.empty());
  int64_t min_sum = 0;
  int64_t min_first = 0;

  for (size_t i = 0; i < load_store_transpose_cnt.size(); ++i) {
    const auto &transpose_cnt = load_store_transpose_cnt[i];
    int64_t current_sum = transpose_cnt.first + transpose_cnt.second;

    if (current_sum < min_sum) {
      min_sum = current_sum;
      min_first = transpose_cnt.first;
      min_index = i;
    } else if (current_sum == min_sum) {
      if (transpose_cnt.first < min_first) {
        min_first = transpose_cnt.first;
        min_index = i;
      }
    }
  }
  return SUCCESS;
}

inline Status SelectOptimalLoopAxisByTransposeCount(
    const std::vector<std::vector<int64_t>> &unique_loop_axes,
    const std::vector<std::pair<int64_t, int64_t>> &load_store_transpose_cnt, std::vector<int64_t> &optimal_loop_axes) {
  size_t optimal_loop_axis_index = 0U;
  GE_ASSERT_SUCCESS(FindOptimalTransposeCount(load_store_transpose_cnt, optimal_loop_axis_index));
  optimal_loop_axes = unique_loop_axes[optimal_loop_axis_index];
  GELOGI("slect optimal loop axes : %s.", AutofuseUtils::VectorToStr(optimal_loop_axes).c_str());
  return SUCCESS;
}

inline bool IsInUpdateLoopAxisBlackList(const NodePtr &node) {
  if (CheckNodeType(node, kDataType) || CheckNodeType(node, kStoreType) || CheckNodeType(node, kOutputType)) {
    GELOGD("node %s(%s) no need update loop axis.", node->GetNamePtr(), node->GetType().c_str());
    return true;
  }
  return false;
}

inline Status UpdateAscGraphWithAppliedLoopAxis(AscGraph &asc_graph, const std::vector<int64_t> &optimal_loop_axes) {
  for (const auto &node : asc_graph.GetAllNodes()) {
    // data、store、output节点不需要刷轴
    if (IsInUpdateLoopAxisBlackList(node)) {
      continue;
    }
    const auto node_opdesc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(node_opdesc);
    const auto output_tensor_desc = node_opdesc->MutableOutputDesc(0);
    GE_ASSERT_NOTNULL(output_tensor_desc);
    auto output_attr = output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
    GE_ASSERT_NOTNULL(output_attr);
    // 只有非空轴信息节点才在此处刷轴，其他节点在后续的补轴过程中刷轴
    if (output_attr->axis.size() != 0U) {
      GELOGD("node %s(%s) update loop axis from %s to %s.", node->GetNamePtr(), node->GetType().c_str(),
             AutofuseUtils::VectorToStr(output_attr->axis).c_str(),
             AutofuseUtils::VectorToStr(optimal_loop_axes).c_str());
      output_attr->axis = optimal_loop_axes;
    }
  }
  return SUCCESS;
}

// 1、删除原本的transpose节点,便于对比轴id获取最优循环轴
// 2、对有轴信息且轴size小于graph轴size的节点预补轴
// 3、找出所有load和store可能循环轴，去重
// 4、根据某个循环轴为基准，应用到loat和store，统计load和store预期反推出的transpose个数
// 5、找出transpose总个数最少的循环轴，如果总个数相等，找出load预期反推出的transpose个数少的循环轴，应用到loat和store
// 6、根据应用后的循环轴，刷新ascgraph图
inline Status OptimizeTransposeCountPro(AscGraph &asc_graph, [[maybe_unused]] const NodePtr &asc_node) {
  GE_ASSERT_SUCCESS(DelAllTrnasposeNode(asc_graph));
  return SUCCESS; // 当前transpose数量优化能力待验证,暂时直接返回
  GE_ASSERT_SUCCESS(PreCompleteAttrs(asc_graph));
  std::vector<std::vector<int64_t>> unique_loop_axes;
  GE_ASSERT_SUCCESS(FindUniqueLoopAxesForLoadStore(asc_graph, unique_loop_axes));
  if (unique_loop_axes.size() <= 1U) {
    GELOGI("only one or zero unique loop axes in graph %s, dont't need to optimize transpose count.",
           asc_graph.GetName().c_str());
    return SUCCESS;
  }
  // 初始化load和store的transpose计数器，pair的first是load的transpose计数器，second是store的transpose计数器
  std::vector<std::pair<int64_t, int64_t>> load_store_transpose_cnt(unique_loop_axes.size(), {0, 0});
  GE_ASSERT_SUCCESS(CountExpectedTransposesForLoopAxis(asc_graph, unique_loop_axes, load_store_transpose_cnt));
  std::vector<int64_t> optimal_loop_axes;
  GE_ASSERT_SUCCESS(
      SelectOptimalLoopAxisByTransposeCount(unique_loop_axes, load_store_transpose_cnt, optimal_loop_axes));
  GE_ASSERT_SUCCESS(UpdateAscGraphWithAppliedLoopAxis(asc_graph, optimal_loop_axes));
  return SUCCESS;
}

inline Status OptimizeTransposeCount(const ComputeGraphPtr &graph) {
  GE_ASSERT_SUCCESS(ProcessAscBackendNodes(graph, OptimizeTransposeCountPro, "optimize_transpose_count"));
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_OPTIMIZE_TRANSPOSE_COUNT_H

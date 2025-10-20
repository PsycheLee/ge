/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "concat_fusion_strategy.h"

#include "backend/backend_spec.h"
#include "can_fuse/backend/backend_utils.h"
#include "utils/autofuse_attrs.h"
#include "can_fuse/strategy/fusion_strategy_registry.h"
#include "utils/auto_fuse_config.h"
#include "utils/autofuse_utils.h"
#include "utils/not_fuse_reason_code.h"

namespace ge {
namespace {
constexpr int32_t kConcatAlgTranspose = 0;
}  // namespace
using namespace autofuse;;
bool ConcatFusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  // 1.concat不能后融合，只处理垂直融合
  const auto attr = BackendUtils::GetAscGraphOutputAttr(node1, node2);
  if ((attr != nullptr) && (attr->GetFuseType() == loop::FuseType::kConcat)) {
    if (BackendUtils::IsVertical(node1, node2)) {
      GELOGI(
          "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][node1 and node2 are vertical fuse, and node1 "
          "is Concat type, concat can not fuse backward]", node1->GetNamePtr(), node1->GetType().c_str(),
          node2->GetNamePtr(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kConcatCanNotFuseBackward));
      return false;
    }
  }

  // 2.node1和node2是垂直融合，且node2不包含concat不能融合
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);
  if (BackendUtils::IsVertical(node1, node2) && !attr2->HasFuseType(loop::FuseType::kConcat)) {
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][node1 and node2 are vertical fuse, and node1 "
        "is Concat type, concat can not fuse backward]", node1->GetNamePtr(), node1->GetType().c_str(),
        node2->GetNamePtr(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kConcatCanNotFuseBackward));
    return false;
  }

  // 3.concat不能和reduce融，不区分垂直融合还是水平融合
  if (attr2->HasFuseType(loop::FuseType::kConcat) && attr1->HasFuseType(loop::FuseType::kReduction)){
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][Concat can not fuse with Reduce, regardless of "
        "whether it is vertical fuse or horizontal fuse]", node1->GetNamePtr(), node1->GetType().c_str(),
        node2->GetNamePtr(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kConcatCanNotFuseWithReduce));
    return false;
  }

  if (attr1->HasFuseType(loop::FuseType::kConcat) && attr2->HasFuseType(loop::FuseType::kReduction)){
    GELOGI("node1 %s(Concat) and node2 %s(Reduction) can not fuse.", node1->GetNamePtr(), node2->GetNamePtr());
    return false;
  }

  // 4.concat不能和concat融合，不区分垂直融合还是水平融合
  if (attr1->HasFuseType(loop::FuseType::kConcat) && attr2->HasFuseType(loop::FuseType::kConcat)){
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][node1 and node2 are both Concat type, Concat "
        "can not fuse with Concat, regardless of whether it is vertical fuse or horizontal fuse]",
        node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
        ge::NotFuseReasonCode(ge::NotFuseReason::kConcatCanNotFuseWithConcat));
    return false;
  }

  const auto backend_spec = optimize::BackendSpec::GetInstance();
  GE_ASSERT_NOTNULL(backend_spec);
  const auto is_fuse_split_or_slice =
      (backend_spec->concat_alg != kConcatAlgTranspose) && BackendUtils::IsVertical(node1, node2) &&
      (attr1->HasFuseType(loop::FuseType::kSliceSplit) || attr1->HasFuseType(loop::FuseType::kSplit) ||
       attr1->HasFuseType(loop::FuseType::kGather));
  GE_CHK_BOOL_RET_SPECIAL_STATUS(is_fuse_split_or_slice, false,
                                 "node1 %s(%s) and node2 %s(%s) can not fuse, "
                                 "the reason is [Concat can not vertical fuse with Split or Slice or Gather]",
                                 node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(),
                                 node2->GetType().c_str());

  // 5.调度轴个数不同不能融合，不区分垂直融合还是水平融合
  ComputeGraphPtr graph1;
  ComputeGraphPtr graph2;
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node1, graph1));
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node2, graph2));
  const auto graph_attr1 = graph1->GetOrCreateAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr1);
  const auto graph_attr2 = graph2->GetOrCreateAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr2);
  if (attr1->HasFuseType(loop::FuseType::kConcat) && graph_attr1->axis.size() < graph_attr2->axis.size()) {
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In concat fusion occasion, node1 sched axis "
        "size(%zu) less than node2 sched axis size(%zu)]", node1->GetNamePtr(), node1->GetType().c_str(), 
        node2->GetNamePtr(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kConcatNodeSchedAxisSizeNotEqual),
        graph_attr1->axis.size(), graph_attr2->axis.size());
    return false;
  }
  if (attr2->HasFuseType(loop::FuseType::kConcat) && graph_attr2->axis.size() < graph_attr1->axis.size()) {
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In concat fusion occasion, node1 sched axis "
        "size(%zu) more than node2 sched axis size(%zu)]", node1->GetNamePtr(), node1->GetType().c_str(), 
        node2->GetNamePtr(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kConcatNodeSchedAxisSizeNotEqual),
        graph_attr1->axis.size(), graph_attr2->axis.size());
    return false;
  }
  return true;
}

bool ConcatFusionStrategy::CanMergeLoop(const NodePtr &node1, const NodePtr &node2) {
  auto attr = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr);
  // concat不能循环合并，有FusedAscBackend场景使用HasFuseType判断
  if (attr->HasFuseType(loop::FuseType::kConcat)) {
    GELOGI("node1 %s(*) and node2 %s(Concat) can not merge.", node1->GetNamePtr(), node2->GetNamePtr());
    return false;
  }
  return true;
}

uint32_t ConcatFusionStrategy::GetFusionPairPriority(const NodePtr &node1, const NodePtr &node2) {
  auto attr = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr);
  uint32_t fusion_priority = kDefaultFusionPriority;
  // 首轮融合才要处理，只有AscBackend场景
  if (attr->GetFuseType() == loop::FuseType::kConcat) {
    fusion_priority = kHighFusionPriority;
    GELOGI("node1 %s(*) and node2 %s(Concat) priority:%u.", node1->GetNamePtr(), node2->GetNamePtr(),
           fusion_priority);
  } else {
    auto attr = BackendUtils::GetNodeAutoFuseAttr(node1);
    GE_ASSERT_NOTNULL(attr);
    if (attr->GetFuseType() == loop::FuseType::kConcat) {
      fusion_priority = kHighFusionPriority;
      GELOGI("node1 %s(Concat) and node2 %s(*) priority:%u.", node1->GetNamePtr(), node2->GetNamePtr(),
             fusion_priority);
    }
  }
  return fusion_priority;
}

uint64_t ConcatFusionStrategy::GetMaxFusionNodesSize(const NodePtr &node1, const NodePtr &node2) {
  const auto &config = AutoFuseConfig::Config().GetFusionStrategySolver();
  uint64_t max_fusion_size = config.max_fusion_size;
  // concat和输入融合时不限制个数
  if (BackendUtils::IsVertical(node1, node2)) {
    auto attr = BackendUtils::GetNodeAutoFuseAttr(node2);
    GE_ASSERT_NOTNULL(attr);
    if (attr->HasFuseType(loop::FuseType::kConcat)) {
      max_fusion_size = std::numeric_limits<uint64_t>::max();
    }
  }
  GELOGI("node1 %s(*) and node2 %s(*) max_fusion_nodes_size:%lu.", node1->GetNamePtr(), node2->GetNamePtr(),
         max_fusion_size);
  return max_fusion_size;
}

uint32_t ConcatFusionStrategy::GetMaxFusionNodeInputSize(const NodePtr &node1, const NodePtr &node2) {
  const auto &config = AutoFuseConfig::Config().GetFusionStrategySolver();
  uint32_t max_input_nums_after_fuse = config.max_input_nums_after_fuse;
  // concat和输入融合时不限制个数
  if (BackendUtils::IsVertical(node1, node2)) {
    auto attr = BackendUtils::GetNodeAutoFuseAttr(node2);
    GE_ASSERT_NOTNULL(attr);
    if (attr->HasFuseType(loop::FuseType::kConcat)) {
      max_input_nums_after_fuse = std::numeric_limits<uint32_t>::max();
    }
  }
  GELOGI("node1 %s(*) and node2 %s(*) max_fusion_node_input_size:%u.", node1->GetNamePtr(), node2->GetNamePtr(),
         max_input_nums_after_fuse);
  return max_input_nums_after_fuse;
}

bool ConcatFusionStrategy::CheckSameSchedAxis(const NodePtr &node1, const NodePtr &node2,
                                              const AxisPairSet &node1_map, const AxisPairSet &node2_map,
                                              const NodeFuseInfo &node_fuse_info) {
  // 此时node1和node2有水平融合，如果：
  // 1.node1和node2只有水平融合，这种场景就不融合
  if (!BackendUtils::IsVertical(node1, node2) && !BackendUtils::IsVertical(node2, node1)) {
    GELOGD("node1 %s(%s) and node2 %s(%s) only horizontal fuse, can not fuse.", node1->GetNamePtr(),
           node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    return false;
  }
  // 2.node1和node2既有水平融合也有垂直融合，需要进行以下判断
  for (const auto &same_input_map : node_fuse_info.GetSameInputMap()) {
    AxisIdAndSizePair node1_axis_id_and_size_pair_list;
    GE_ASSERT_SUCCESS(BackendUtils::GetScheduleAxisInfo(node1, same_input_map.first, node1_map,
                                                        node1_axis_id_and_size_pair_list));
    AxisIdAndSizePair node2_axis_id_and_size_pair_list;
    GE_ASSERT_SUCCESS(BackendUtils::GetScheduleAxisInfo(node2, same_input_map.second, node2_map,
                                                        node2_axis_id_and_size_pair_list));
    // 判断两个节点的循环轴和轴的大小是否相同
    if (node1_axis_id_and_size_pair_list.size() != node2_axis_id_and_size_pair_list.size()) {
      GELOGD(
          "node1 %s(%s) node1_axis_id_and_size_pair_list size: %zu and node2 %s(%s) node2_axis_id_and_size_pair_list "
          "size: %zu are not equal, can not fuse.", node1->GetNamePtr(), node1->GetType().c_str(),
          node1_axis_id_and_size_pair_list.size(), node2->GetNamePtr(), node2->GetType().c_str(),
          node2_axis_id_and_size_pair_list.size());
      return false;
    }

    for (auto i = 0U; i < node1_axis_id_and_size_pair_list.size(); ++i) {
      const auto node1_axis_id_and_size_pair = node1_axis_id_and_size_pair_list[i];
      const auto node2_axis_id_and_size_pair = node2_axis_id_and_size_pair_list[i];
      if (node1_axis_id_and_size_pair.first != node2_axis_id_and_size_pair.first ||
          node1_axis_id_and_size_pair.second != node2_axis_id_and_size_pair.second) {
        GELOGD(
            "node1 %s(%s) axis id(%ld) and size(%s) and node2 %s(%s) axis id(%ld) and size(%s) are not equal, "
            "can not fuse.", node1->GetNamePtr(), node1->GetType().c_str(), node1_axis_id_and_size_pair.first,
            std::string(node1_axis_id_and_size_pair.second.Str().get()).c_str(), node2->GetNamePtr(),
            node2->GetType().c_str(), node2_axis_id_and_size_pair.first,
            std::string(node2_axis_id_and_size_pair.second.Str().get()).c_str());
        return false;
      }
    }
  }
  return true;
}

REGISTER_FUSION_STRATEGY(ConcatFusionStrategy, loop::FuseType::kConcat);
}  // namespace ge

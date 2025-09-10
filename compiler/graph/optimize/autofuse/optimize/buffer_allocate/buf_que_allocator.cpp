/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "buf_que_allocator.h"
#include <queue>
#include "ascir_ops.h"
#include "ascgen_log.h"
#include "ascir_ops_utils.h"
#include "schedule_utils.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "graph_utils.h"
#include "common_utils.h"
#include "platform/platform_factory.h"

using namespace ge::ascir_op;
using namespace ge::ops;

namespace {
constexpr int32_t kDefaultGid = 0;
constexpr int32_t kBeforeBrcGid = 1;
constexpr int32_t kAfterReduceGid = 2;
constexpr int32_t kDefaultGroup = -1;
constexpr size_t kMaxVecQueNum = 4UL;

bool PreHasReduce(ge::AscNode &node) {
  if (node.attr.api.compute_type == ge::ComputeType::kComputeReduce) {
    return true;
  }
  for (auto &input : node.inputs()) {
    if (input == nullptr) {
      continue;
    }
    const auto last_node = ge::ascir::AscTensorUtils::GetOwner(*input);
    auto asc_node = dynamic_cast<ge::AscNode *>(last_node);
    if (PreHasReduce(*asc_node)) {
      return true;
    }
  }
  return false;
}

const std::set<std::string> kApiSupportInplaceInfo = {
    Neg::Type,        Abs::Type, Exp::Type,     Sqrt::Type,    Rsqrt::Type,   Relu::Type,
    Reciprocal::Type, Erf::Type, Tanh::Type,    Add::Type,     Sub::Type,     Mul::Type,
    TrueDiv::Type,    Div::Type, Minimum::Type, Maximum::Type, Sigmoid::Type, LeakyRelu::Type,
};

bool IsSupportInplace(const ge::AscNodePtr &node) {
  // 1. 不在白名单中不支持复用
  if (kApiSupportInplaceInfo.find(node->GetType()) == kApiSupportInplaceInfo.end()) {
    GELOGD("Node %s[%s] not support inplace.", node->GetTypePtr(), node->GetNamePtr());
    return false;
  }
  // 2. 当前节点如果是多输出，不支持复用（白名单可保证没有多输出节点，但是还是加一个校验）
  GE_WARN_ASSERT(node->GetAllOutDataAnchorsSize() == 1U, "%s[%s] not support output anchor size=%u.",  // 单输出
                 node->GetTypePtr(), node->GetNamePtr(), node->GetAllOutDataAnchorsSize());
  GE_WARN_ASSERT(node->GetInDataNodesSize() > 0UL,  // 多输入
                 "%s[%s] not support input size=0.", node->GetTypePtr(), node->GetNamePtr());
  GE_WARN_ASSERT(node->GetOutDataNodesSize() > 0UL,  // 单输出，多引用
                 "%s[%s] not support output size=0.", node->GetTypePtr(), node->GetNamePtr());

  // 3. 若节点的任一输入是个单输出多引用，则不支持复用（存在优化空间，当前先不细化）
  for (const auto &input_node : node->GetInDataNodes()) {
    if (input_node->GetOutDataNodesSize() > 1U) {
      GELOGD("Node %s[%s] has %u output， not support inplace.", input_node->GetTypePtr(), input_node->GetNamePtr());
      return false;
    }
  }
  // 4. 输入输出节点数据类型不同，不支持复用
  auto tmp_dtype = ge::DT_MAX;
  for (const auto &input : node->inputs()) {
    if (tmp_dtype == ge::DT_MAX) {
      tmp_dtype = input->attr.dtype;
    } else if (tmp_dtype != input->attr.dtype) {
      const auto &dtype_str1 = ge::TypeUtils::DataTypeToSerialString(tmp_dtype).c_str();
      const auto &dtype_str2 = ge::TypeUtils::DataTypeToSerialString(input->attr.dtype).c_str();
      GELOGD("Node %s[%s] input data type not equal (%s, %s).", node->GetTypePtr(), node->GetNamePtr(), dtype_str1,
             dtype_str2);
      return false;
    }
  }
  for (const auto output : node->outputs()) {
    if (tmp_dtype != output->attr.dtype) {
      const auto &dtype_str1 = ge::TypeUtils::DataTypeToSerialString(tmp_dtype).c_str();
      const auto &dtype_str2 = ge::TypeUtils::DataTypeToSerialString(output->attr.dtype).c_str();
      GELOGD("Node %s[%s] output data type not equal (%s, %s).", node->GetTypePtr(), node->GetNamePtr(), dtype_str1,
             dtype_str2);
      return false;
    }
    // 5. 输出只支持TBuf复用
    if (output->attr.mem.alloc_type != ge::AllocType::kAllocTypeBuffer) {
      GELOGD("Node %s[%s] output buffer type is %u, only support TBuf", node->GetTypePtr(), node->GetNamePtr(),
             output->attr.mem.alloc_type);
      return false;
    }
  }
  return true;
}

ge::AscTensorAttr *GetInplaceReuseInputAttr(const ge::AscNodePtr &node) {
  // 优先复用输入中，第1个TBuf
  for (const auto &input : node->inputs()) {
    if (input->attr.mem.alloc_type == ge::AllocType::kAllocTypeBuffer) {
      return &input->attr;
    }
  }
  return nullptr;
}
}  // namespace

namespace optimize {
struct NodeLifecycle {
  ge::AscNodePtr node;
  int64_t start;
  int64_t end;
  mutable uint32_t seen_nums;
};

struct LifecycleComparator {
  bool operator()(const NodeLifecycle &lhs, const NodeLifecycle &rhs) const {
    return (lhs.seen_nums > rhs.seen_nums) || ((lhs.end - lhs.start) > (rhs.end - rhs.start)) ||
           (lhs.node->GetOpDesc()->GetId() < rhs.node->GetOpDesc()->GetId());
  }
};
using LifecycleSet = std::set<NodeLifecycle, LifecycleComparator>;

static bool GetOverlapWithSetFlag(NodeLifecycle &node, LifecycleSet &set) {
  bool overlap = false;
  for (auto &it : set) {
    if (!(node.end < it.start || it.end < node.start)) {
      overlap = true;
      node.seen_nums++;
      it.seen_nums++;
    }
  }
  return overlap;
}

static std::list<LifecycleSet> FindOverlappingNodeSets(const std::vector<NodeLifecycle> &lifecycles) {
  std::list<LifecycleSet> overlapping_sets;
  const size_t total_cycle_size = lifecycles.size();
  std::vector<bool> used(total_cycle_size, false);
  for (size_t i = 0UL; i < total_cycle_size; ++i) {
    if (used[i]) {
      continue;
    }
    LifecycleSet cur_set = {lifecycles[i]};
    used[i] = true;
    for (size_t j = i + 1UL; j < total_cycle_size; ++j) {
      NodeLifecycle cur = lifecycles[j];
      if (!used[j] && GetOverlapWithSetFlag(cur, cur_set)) {
        cur_set.emplace(cur);
        used[j] = true;
      }
    }
    std::set<int64_t> used_que_ids;
    for (const auto &iter : cur_set) {
      used_que_ids.emplace(iter.node->outputs[0].attr.que.id);
    }
    if (used_que_ids.size() > kMaxVecQueNum) {
      overlapping_sets.push_back(cur_set);
    }
  }
  return overlapping_sets;
}

static void UpdateUpGroupId(ge::AscNode &node, int32_t group_id, ascir::ComputeType stop_type,
                            TensorReuseAttrMap &tensor_attr_to_sch_attr) {
  if (node.attr.api.compute_type == stop_type) {
    return;
  }
  for (const auto &input : node.inputs()) {
    tensor_attr_to_sch_attr[&input->attr].group_id = group_id;
    const auto last_node = ge::ascir::AscTensorUtils::GetOwner(*input);
    auto asc_node = dynamic_cast<ge::AscNode *>(last_node);
    UpdateUpGroupId(*asc_node, group_id, stop_type, tensor_attr_to_sch_attr);
  }
}

static void UpdateDownGroupId(const ascir::NodeView &node, int32_t group_id, ascir::ComputeType stop_type,
                              TensorReuseAttrMap &tensor_attr_to_sch_attr) {
  if (ScheduleUtils::GetComputeType(node) == stop_type) {
    return;
  }
  for (const auto &output : node->outputs()) {
    tensor_attr_to_sch_attr[&output->attr].group_id = group_id;
    for (auto &peer_input : output->anchor.GetPeerInDataAnchors()) {
      auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
      UpdateDownGroupId(next_node, group_id, stop_type, tensor_attr_to_sch_attr);
    }
  }
}

static void SetGroupId(const ascir::NodeView &node, int32_t group_id, TensorReuseAttrMap &tensor_attr_to_sch_attr) {
  for (const auto &output : node->outputs()) {
    tensor_attr_to_sch_attr[&output->attr].group_id = group_id;
  }
}

static void HasAllMark(const ascir::NodeView &node, bool &has_mark_group_id,
                       TensorReuseAttrMap &tensor_attr_to_sch_attr) {
  for (const auto &output : node->outputs()) {
    if (tensor_attr_to_sch_attr[&output->attr].group_id == kDefaultGroup) {
      has_mark_group_id = false;
      break;
    }
  }
}

Status BufQueAllocator::AllocBufQueForSingleImplGraph(ge::AscGraph &impl_graph, bool is_reduce_mem_reuse) const {
  size_t total_vecin_nums{0UL};
  size_t total_vecout_nums{0UL};
  AllocateWithinGroup(impl_graph, total_vecin_nums, total_vecout_nums, is_reduce_mem_reuse);

  if (total_vecin_nums > kMaxVecQueNum) {
    GELOGD("Graph [%s] occupies [%zu] vecin ques, exceeding limit [%zu]. Attempting to shorten lifetime.",
           impl_graph.GetName().c_str(), total_vecin_nums, kMaxVecQueNum);
    GE_CHK_STATUS_RET(ShortenVecinLifetime(impl_graph), "Failed to shorten vecin lifetime for graph [%s].",
                      impl_graph.GetName().c_str());
    AllocateWithinGroup(impl_graph, total_vecin_nums, total_vecout_nums, is_reduce_mem_reuse);
  }

  if (total_vecout_nums > kMaxVecQueNum) {
    GELOGD("Graph [%s] occupies [%zu] vecout ques, exceeding limit [%zu]. Attempting to shorten lifetime.",
           impl_graph.GetName().c_str(), total_vecout_nums, kMaxVecQueNum);
    GE_CHK_STATUS_RET(ShortenVecoutLifetime(impl_graph), "Failed to shorten vecout lifetime for graph [%s].",
                      impl_graph.GetName().c_str());
    AllocateWithinGroup(impl_graph, total_vecin_nums, total_vecout_nums, is_reduce_mem_reuse);
  }

  // 超过限制存在kernel卡死风险
  GE_CHK_BOOL_ONLY_LOG(
      total_vecin_nums <= kMaxVecQueNum && total_vecout_nums <= kMaxVecQueNum,
      "Graph [%s] still exceeds queue limits after lifetime adjustment: vecin=%zu, vecout=%zu, may be error.",
      impl_graph.GetName().c_str(), total_vecin_nums, total_vecout_nums);
  return ge::SUCCESS;
}

Status BufQueAllocator::AllocBufQue(::ascir::FusedScheduledResult &fused_scheduled_result) {
  const auto &platform = PlatformFactory::GetInstance().GetPlatform();
  GE_CHECK_NOTNULL(platform, "Platform is not found.");

  GE_CHK_STATUS_RET(AllocateForIoNodes(fused_scheduled_result), "AllocateForIoNodes failed");
  for (auto &scheduled_results : fused_scheduled_result.node_idx_to_scheduled_results) {
    for (auto &scheduled_result : scheduled_results) {
      for (auto &schedule_group : scheduled_result.schedule_groups) {
        for (auto &impl_graph : schedule_group.impl_graphs) {
          // partition sub funcs before allocate
          GE_ASSERT_SUCCESS(platform->PartitionSubFunctions(impl_graph), "Failed to partition vf func for graph %s.",
                            impl_graph.GetName().c_str());

          GE_ASSERT_SUCCESS(AllocBufQueForSingleImplGraph(impl_graph, scheduled_result.is_reduce_mem_reuse),
                            "Failed to allocate buf que for graph [%s].", impl_graph.GetName().c_str());
        }
      }
    }
  }
  return ge::GRAPH_SUCCESS;
}

Status BufQueAllocator::AllocateForIoNodes(const ge::AscGraph &impl_graph) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (IsOps<Data>(node) || IsOps<Output>(node)) {
      int64_t index = -1;
      GE_CHK_STATUS_RET(node->attr.ir_attr->GetAttrValue("index", index), "Get attr index failed, node = %s[%s]",
                        node->GetNamePtr(), node->GetTypePtr());
      auto &index_to_tensor_id = node_type_to_index_to_tensor_id_[node->GetType()];
      const auto it = index_to_tensor_id.find(index);
      int64_t tensor_id;
      if (it != index_to_tensor_id.cend()) {
        tensor_id = it->second;
        GELOGI("same index, cur_node: %s", node->GetName().c_str());
        auto &index_to_node = node_type_to_index_to_node_[node->GetType()];
        if (node->GetName().size() < index_to_node[index]->GetName().size()) {
          index_to_node[index] = node;
        }
      } else {
        tensor_id = prev_tensor_id_++;
        index_to_tensor_id[index] = tensor_id;
        node_type_to_index_to_node_[node->GetType()][index] = node;
      }
      if (IsOps<Data>(node)) {
        SetGlobalMemInfo(node->outputs[0], tensor_id);
      } else {
        if (node->GetInDataNodesSize() != 0UL) {
          SetGlobalMemInfo(node->inputs[0], tensor_id);
        }
        SetGlobalMemInfo(node->outputs[0], tensor_id);
      }
      GELOGI("node: %s[%s] set tensor_id = %ld", node->GetName().c_str(), node->GetType().c_str(), tensor_id);
      continue;
    }
    // workspace 根据name来确定是否是同一块内存提前分配好id
    if (IsOps<Workspace>(node)) {
      int64_t tensor_id;
      const auto it = workspace_name_to_tensor_id_.find(node->GetName());
      if (it != workspace_name_to_tensor_id_.end()) {
        tensor_id = it->second;
      } else {
        tensor_id = prev_tensor_id_++;
        node_type_to_index_to_node_[node->GetType()][static_cast<int64_t>(workspace_name_to_tensor_id_.size())] = node;
        workspace_name_to_tensor_id_[node->GetName()] = tensor_id;
      }
      if (node->GetInDataNodesSize() != 0UL) {
        SetGlobalMemInfo(node->inputs[0], tensor_id);
      }
      SetGlobalMemInfo(node->outputs[0], tensor_id);
      GELOGI("node: %s[%s] set tensor_id = %ld", node->GetName().c_str(), node->GetType().c_str(), tensor_id);
    }
  }
  return ge::GRAPH_SUCCESS;
}

Status BufQueAllocator::AllocateForIoNodes(::ascir::FusedScheduledResult &fused_scheduled_result) {
  for (auto &scheduled_results : fused_scheduled_result.node_idx_to_scheduled_results) {
    for (auto &result : scheduled_results) {
      for (auto &schedule_group : result.schedule_groups) {
        for (auto &impl_graph : schedule_group.impl_graphs) {
          GE_CHK_STATUS_RET(AllocateForIoNodes(impl_graph), "AllocateForIoNodes failed, graph = %s",
                            impl_graph.GetName().c_str());
        }
      }
    }
  }
  for (const auto &index_and_node : node_type_to_index_to_node_[Data::Type]) {
    fused_scheduled_result.input_nodes.emplace_back(index_and_node.second);
  }
  for (const auto &index_and_node : node_type_to_index_to_node_[Output::Type]) {
    fused_scheduled_result.output_nodes.emplace_back(index_and_node.second);
  }
  for (const auto &index_and_node : node_type_to_index_to_node_[Workspace::Type]) {
    fused_scheduled_result.workspace_nodes.emplace_back(index_and_node.second);
  }
  return ge::GRAPH_SUCCESS;
}

Status BufQueAllocator::SetOutputTensorAttr(const ge::AscGraph &impl_graph) const {
  auto tensor_id = prev_tensor_id_;
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    // 前面在IO分配时已经分配过了
    static std::set<std::string> allocated_types = {Data::Type, Workspace::Type, Store::Type, Output::Type};
    if (allocated_types.count(node->GetType()) > 0UL) {
      continue;
    }

    if (IsOps<Scalar>(node) || IsOps<IndexExpr>(node)) {
      node->outputs[0].attr.mem.tensor_id = tensor_id++;
      continue;
    }
    GE_CHK_STATUS_RET(GetAndSetNodeTempBuffer(node), "Get and set node temp buffers failed.");

    for (auto output : node->outputs()) {
      output->attr.mem.tensor_id = tensor_id++;
      output->attr.mem.hardware = ge::MemHardware::kMemHardwareUB;
      // Currently, we don't support inplace/merge optimization
      output->attr.opt.ref_tensor = ge::kIdNone;
      output->attr.opt.merge_scope = ge::kIdNone;

      // if tensor is used by other unit, use tque
      const bool output_use_by_other_unit = IsTensorUsedByOtherUnit(node, output);
      if (output_use_by_other_unit) {
        output->attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
        output->attr.buf.id = ge::kIdNone;
        if (node->attr.api.unit == ge::ComputeUnit::kUnitMTE2) {
          output->attr.mem.position = ge::Position::kPositionVecIn;
        } else {
          output->attr.mem.position = ge::Position::kPositionVecOut;
        }
      } else {
        output->attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
        output->attr.que = {.id = ge::kIdNone, .depth = 1, .buf_num = 1};
        if (node->attr.api.unit == ge::ComputeUnit::kUnitVector) {
          output->attr.mem.position = ge::Position::kPositionVecCalc;
        }
      }
    }
  }
  return ge::GRAPH_SUCCESS;
}

Status BufQueAllocator::GetAndSetNodeTempBuffer(const ge::AscNodePtr &node) {
  auto impl = ascgen_utils::GetAscIrCodegenImpl(node->GetType());
  GE_ASSERT_NOTNULL(impl, "GetAscIrCodegenImpl of node %s[%s] is null", node->GetTypePtr(), node->GetNamePtr());
  std::vector<std::unique_ptr<ge::TmpBufDesc>> buffers =
      impl->CalcTmpBufSize(*node);  // 新注册方式获取路径，在impl里注册
  if (buffers.empty()) {
    buffers = ge::ascir::CalcAscNodeTmpSize(*node);  // 老注册方式获取路径，后续废弃
  }
  GE_LOGI_IF(buffers.empty(), "Node(%s/%s) temporary buffers are empty.", node->GetTypePtr(), node->GetNamePtr());
  for (const auto &b : buffers) {
    GELOGD("Node(%s/%s) temp buffer size=%s, axis=%ld", node->GetTypePtr(), node->GetNamePtr(), b->size.Str().get(),
           b->life_time_axis_id);
  }
  for (auto &buf_desc : buffers) {
    if (buf_desc != nullptr) {
      ge::TmpBuffer temp_buffer;
      temp_buffer.buf_desc = std::move(*buf_desc);
      node->attr.tmp_buffers.emplace_back(temp_buffer);
    }
  }
  buffers.clear();
  return ge::SUCCESS;
}

bool BufQueAllocator::IsTensorUsedByOtherUnit(const ge::AscNodePtr &node, const ge::AscTensor *output) {
  if (IsOps<Load>(node) || IsOps<Gather>(node)) {
    return true;
  }
  for (const auto &input : output->anchor.GetPeerInDataAnchorsPtr()) {
    GE_ASSERT_NOTNULL(input);
    auto peer_node = std::dynamic_pointer_cast<ge::AscNode>(input->GetOwnerNode());
    GE_ASSERT_NOTNULL(peer_node);
    if (node->attr.api.unit != peer_node->attr.api.unit) {
      return true;
    }
  }
  return false;
}

void BufQueAllocator::SetGlobalMemInfo(const ge::AscTensor &tensor, int64_t tensor_id) {
  tensor.attr.mem.tensor_id = tensor_id;
  tensor.attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  tensor.attr.mem.hardware = ge::MemHardware::kMemHardwareGM;
  tensor.attr.mem.position = ge::Position::kPositionGM;
  tensor.attr.buf.id = ge::kIdNone;
  tensor.attr.que.id = ge::kIdNone;
}

void BufQueAllocator::DoBufQueAllocate(const ge::AscGraph &graph, TensorReuseAttrMap &tensor_attr_to_sch_attr,
                                       size_t &total_vecin_nums, size_t &total_vecout_nums) {
  BufferPool pool;
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    const auto &reuse_input_attr = IsSupportInplace(node) ? GetInplaceReuseInputAttr(node) : nullptr;
    const auto &reuse_sch_attr = tensor_attr_to_sch_attr[reuse_input_attr];
    const auto input_buf_id = reuse_input_attr == nullptr ? ge::kIdNone : reuse_input_attr->buf.id;

    // 遍历输出，申请空间
    for (auto &output : node->outputs()) {
      const auto ref_count = output->anchor.GetPeerInDataNodesSize();
      if (ScheduleUtils::IsStore(node)) {
        continue;
      }
      auto &sch_attr = tensor_attr_to_sch_attr[&output->attr];
      const auto group = sch_attr.group_id;
      const auto pos = output->attr.mem.position;

      if (pos == ge::Position::kPositionVecIn) {
        // vecin复用vecin
        const int64_t que_id = pool.AllocateTQue(pos, sch_attr.can_be_reused, output->attr.mem.reuse_id, ref_count);
        const int64_t buf_num = sch_attr.can_be_reused ? 2 : 1;
        output->attr.que = {.id = que_id, .depth = 2, .buf_num = buf_num};
      } else if (pos == ge::Position::kPositionVecOut) {
        // vecout复用vecout
        const int64_t que_id = pool.AllocateTQue(pos, sch_attr.can_be_reused, output->attr.mem.reuse_id, ref_count);
        const int64_t buf_num = ascgen_utils::IsNodeCacheable(node) && !sch_attr.can_be_reused ? 1 : 2;
        output->attr.que = {.id = que_id, .depth = 2, .buf_num = buf_num};
      } else {
        // vec复用vec
        output->attr.buf.id =
            pool.AllocateTBuf(group, sch_attr.can_be_reused, reuse_sch_attr.can_be_reused, input_buf_id, ref_count);
      }
    }

    // 遍历输入，释放空间
    for (const auto &input_tensor : node->inputs()) {
      const auto &sch_attr = tensor_attr_to_sch_attr[&input_tensor->attr];
      // 仅释放可复用的空间
      if (!sch_attr.can_be_reused) {
        continue;
      }
      const auto pos = input_tensor->attr.mem.position;
      if (pos == ge::Position::kPositionVecCalc) {
        pool.ReleaseTBuf(sch_attr.group_id, input_tensor->attr.buf.id);
      } else if (pos == ge::Position::kPositionVecIn || pos == ge::Position::kPositionVecOut) {
        pool.ReleaseTQue(pos, input_tensor->attr.que.id);
      }
    }
  }
  total_vecin_nums = pool.GetTQueAllocatedIdCount(ge::Position::kPositionVecIn);
  total_vecout_nums = pool.GetTQueAllocatedIdCount(ge::Position::kPositionVecOut);
}

static void MarkUnReusableTensor(const ascir::NodeView &node, TensorReuseAttrMap &tensor_attr_to_sch_attr,
                                 bool is_reduce_mem_reuse) {
  for (const auto &output : node->outputs()) {
    if (output->attr.mem.alloc_type == ge::AllocType::kAllocTypeBuffer &&
        ascgen_utils::IsScalarInput(output->attr.repeats)) {
      tensor_attr_to_sch_attr[&output->attr].can_be_reused = false;
    }
    // Reduce节点是VecOut的时候，其不可复用其他空间
    if (ScheduleUtils::IsReduce(node) && output->attr.mem.position == ge::Position::kPositionVecOut) {
      tensor_attr_to_sch_attr[&output->attr].can_reuse_other_mem = false;
    }
  }

  if (!is_reduce_mem_reuse && !ScheduleUtils::IsStore(node)) {
    tensor_attr_to_sch_attr[&node->outputs[0].attr].can_be_reused = false;
  }

  if (!ascgen_utils::IsNodeCacheable(node)) {
    return;
  }
  for (const auto &out_tensor : node->outputs()) {
    const auto &next_in_anchors = out_tensor->anchor.GetPeerInDataAnchors();
    if (next_in_anchors.empty()) {
      continue;
    }
    const auto &next_in_node = next_in_anchors.at(0)->GetOwnerNode();
    // 当前节点缓存，子节点不缓存，那当前节点输出空间不可被复用
    if (next_in_node != nullptr && !ascgen_utils::IsNodeCacheable(next_in_node)) {
      tensor_attr_to_sch_attr[&out_tensor->attr].can_be_reused = false;
    }
  }
}

// broadcast前的节点分为一组
// reduce后braodcast前的节点分为一组
// gather和scatter的index分为一组
// 其他节点分为一组
// 定义一个数据结构，重新遍历所有节点，根据节点的size，将节点分为不同的group
// 从输入开始遍历图，找到节点所属的组，然后从那个组中获取编号，每个组维护一个队列。
// 按照节点顺序遍历计算图，通过GetAllNodes得到的即为此顺序。
static void GroupAllNodes(const ge::AscGraph &graph, TensorReuseAttrMap &tensor_attr_to_sch_attr,
                          bool is_reduce_mem_reuse) {
  // 默认：0
  // broadcast前：1
  // reduce后broadcast前：2
  // gather和scatter的index：3

  bool is_reduce_after = false;
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node)) {
      is_reduce_after = true;
    }
    SetGroupId(node, kDefaultGroup, tensor_attr_to_sch_attr);
    MarkUnReusableTensor(node, tensor_attr_to_sch_attr, !is_reduce_after || is_reduce_mem_reuse);
  }

  for (const auto &node : graph.GetAllNodes()) {
    bool has_mark_group_id = true;
    HasAllMark(node, has_mark_group_id, tensor_attr_to_sch_attr);
    if (has_mark_group_id) {
      continue;
    }

    if (ScheduleUtils::IsBroadcast(node)) {
      SetGroupId(node, kDefaultGid, tensor_attr_to_sch_attr);
      if (!PreHasReduce(*node)) {
        UpdateUpGroupId(*node, kBeforeBrcGid, ge::ComputeType::kComputeInvalid, tensor_attr_to_sch_attr);
      }
    } else if (ScheduleUtils::IsReduce(node)) {
      SetGroupId(node, kAfterReduceGid, tensor_attr_to_sch_attr);
      UpdateDownGroupId(node, kAfterReduceGid, ge::ComputeType::kComputeBroadcast, tensor_attr_to_sch_attr);
    } else if (!ScheduleUtils::IsStore(node) && !ScheduleUtils::IsBuffer(node)) {
      SetGroupId(node, kDefaultGid, tensor_attr_to_sch_attr);
    }
    // todo gather and scatter
  }
}

// reuse id 和que id 是独立编码，分reuse id时只区分复用和共用, 不考虑是否在一个que内。reuse id相同表示共用，否则表示复用
static void AllocateReuseId(const ge::AscGraph &graph, TensorReuseAttrMap &tensor_attr_to_sch_attr) {
  int64_t reuse_id = 0;
  std::map<int64_t, int64_t> out_id_to_reuse_id;
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (const auto &output : node->outputs()) {
      if (ScheduleUtils::IsStore(node)) {
        continue;
      }
      auto &sch_attr = tensor_attr_to_sch_attr[&output->attr];
      if (output->attr.mem.position == ge::Position::kPositionVecIn) {
        auto output_nodes = node->GetOutNodes();
        if ((output_nodes.size() != 1UL) || !sch_attr.can_be_reused) {
          output->attr.mem.reuse_id = reuse_id++;
          continue;
        }
        auto iter = out_id_to_reuse_id.find(output_nodes.at(0)->GetOpDescBarePtr()->GetId());
        if (iter != out_id_to_reuse_id.end()) {
          output->attr.mem.reuse_id = iter->second;
        } else {
          out_id_to_reuse_id[output_nodes.at(0)->GetOpDescBarePtr()->GetId()] = reuse_id;
          output->attr.mem.reuse_id = reuse_id++;
        }
      } else if (output->attr.mem.position == ge::Position::kPositionVecOut) {
        output->attr.mem.reuse_id = reuse_id++;
      } else {
        output->attr.mem.reuse_id = ge::kIdNone;
      }
    }
  }
}

void BufQueAllocator::AllocateWithinGroup(ge::AscGraph &graph, size_t &total_vecin_nums, size_t &total_vecout_nums,
                                          bool is_reduce_mem_reuse) const {
  (void)SetOutputTensorAttr(graph);
  TensorReuseAttrMap tensor_attr_to_sch_attr;
  GroupAllNodes(graph, tensor_attr_to_sch_attr, is_reduce_mem_reuse);
  AllocateReuseId(graph, tensor_attr_to_sch_attr);
  DoBufQueAllocate(graph, tensor_attr_to_sch_attr, total_vecin_nums, total_vecout_nums);
}

Status BufQueAllocator::ShortenVecinLifetime(ge::AscGraph &graph) {
  // step1 init lifecycles
  std::vector<NodeLifecycle> lifecycles;
  for (const auto &node : graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (!IsOps<Load>(node)) {
      continue;
    }
    NodeLifecycle lifecycle{node, node->GetOpDescBarePtr()->GetId(), node->GetOpDescBarePtr()->GetId(), 1U};
    for (const auto &out_node : node->GetOutDataNodesPtr()) {
      lifecycle.end = std::max(lifecycle.end, out_node->GetOpDescBarePtr()->GetId());
    }
    GELOGD("Load [%s]'s lifecycle is in [%ld, %ld].", node->GetNamePtr(), lifecycle.start, lifecycle.end);
    lifecycles.emplace_back(lifecycle);
  }

  // // step 2 get overlapping-lifecycle loads with more than 4 que ids.
  std::list<LifecycleSet> all_sets = FindOverlappingNodeSets(lifecycles);

  // step3 insert Ub2Ub after the load that has seen the most nodes.
  while (!all_sets.empty()) {
    LifecycleSet load_set = std::move(all_sets.front());
    all_sets.erase(all_sets.begin());

    GE_ASSERT_TRUE(!load_set.empty());

    auto top_cycle = load_set.begin();
    const std::string ub_name = "ub_cpy_" + top_cycle->node->GetName();
    Ub2ub ub2ub(ub_name.c_str());
    ge::AscNodePtr ub2ub_node = graph.AddNode(ub2ub);
    GE_ASSERT_NOTNULL(ub2ub_node);

    auto load_out_anchor = top_cycle->node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(load_out_anchor);
    for (auto &peer_in_anchor : load_out_anchor->GetPeerInDataAnchors()) {
      GE_ASSERT_SUCCESS(ge::GraphUtils::RemoveEdge(load_out_anchor, peer_in_anchor));
      GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(ub2ub_node->GetOutDataAnchor(0), peer_in_anchor));
    }
    GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(load_out_anchor, ub2ub_node->GetInDataAnchor(0)));
    ub2ub_node->attr.sched = top_cycle->node->attr.sched;
    ub2ub_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
    ub2ub_node->attr.api.type = ge::ApiType::kAPITypeCompute;
    ub2ub_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
    ub2ub_node->outputs[0].attr = top_cycle->node->outputs[0].attr;
    ub2ub_node->outputs[0].attr.buf = {};
    ub2ub_node->outputs[0].attr.que = {};
    load_set.erase(top_cycle);

    auto split_lists = FindOverlappingNodeSets({load_set.begin(), load_set.end()});
    if (!split_lists.empty()) {
      all_sets.insert(all_sets.end(), split_lists.begin(), split_lists.end());
    }
  }
  GE_ASSERT_GRAPH_SUCCESS(TopoSortByLoadPriority(graph), "Failed to do topologic for graph:[%s].",
                          graph.GetName().c_str());

  return ge::SUCCESS;
}

Status BufQueAllocator::ShortenVecoutLifetime(ge::AscGraph &graph) {
  // step1 init lifecycles
  std::vector<NodeLifecycle> lifecycles;
  for (const auto &node : graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    NodeLifecycle lifecycle{node, std::numeric_limits<int64_t>::max(), node->GetOpDescBarePtr()->GetId(), 1U};
    bool has_vecout = false;
    for (const auto &in_anchor : node->GetAllInDataAnchorsPtr()) {
      GE_ASSERT_NOTNULL(in_anchor);
      auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
      if (peer_out_anchor == nullptr) {
        continue;
      }
      auto peer_node = peer_out_anchor->GetOwnerNodeBarePtr();
      GE_ASSERT_NOTNULL(peer_node);
      for (const auto &out_node : node->GetOutDataNodesPtr()) {
        GE_ASSERT_NOTNULL(out_node);
        if (out_node->GetType() == Store::Type) {
          lifecycle.start = std::min(lifecycle.start, peer_node->GetOpDescBarePtr()->GetId());
        }
      }
    }

    for (const auto &out_node : node->GetOutDataNodesPtr()) {
      GE_ASSERT_NOTNULL(out_node);
      if (out_node->GetType() == Store::Type) {
        has_vecout = true;
      }
      lifecycle.start = std::min(lifecycle.start, out_node->GetOpDescBarePtr()->GetId());
      lifecycle.end = std::max(lifecycle.end, out_node->GetOpDescBarePtr()->GetId());
    }
    if (has_vecout) {
      GELOGD("Vecout [%s]'s lifecycle is in [%ld, %ld].", node->GetNamePtr(), lifecycle.start, lifecycle.end);
      lifecycles.emplace_back(lifecycle);
    }
  }

  // // step 2 get overlapping-lifecycle vecout with more than 4 que ids.
  std::list<LifecycleSet> all_sets = FindOverlappingNodeSets(lifecycles);

  // step3 insert Ub2Ub after the vecout that has seen the most nodes.
  while (!all_sets.empty()) {
    LifecycleSet vecout_set = std::move(all_sets.front());
    all_sets.erase(all_sets.begin());
    GE_ASSERT_TRUE(!vecout_set.empty());

    auto top_cycle = vecout_set.begin();
    size_t idx = 0UL;
    for (const auto &out_data_anchor : top_cycle->node->GetAllOutDataAnchors()) {
      GE_ASSERT_NOTNULL(out_data_anchor);
      for (const auto &peer_in_anchor : out_data_anchor->GetPeerInDataAnchors()) {
        GE_ASSERT_NOTNULL(peer_in_anchor);
        auto peer_in_node = peer_in_anchor->GetOwnerNodeBarePtr();
        GE_ASSERT_NOTNULL(peer_in_node);
        if (peer_in_node->GetType() != Store::Type) {
          continue;
        }
        // add ub_2ub
        const std::string ub_name = "ub_cpy_" + top_cycle->node->GetName() + "_" + std::to_string(idx);
        Ub2ub ub2ub(ub_name.c_str());
        ge::AscNodePtr ub2ub_node = graph.AddNode(ub2ub);
        GE_ASSERT_NOTNULL(ub2ub_node);

        GE_ASSERT_SUCCESS(ge::GraphUtils::RemoveEdge(out_data_anchor, peer_in_anchor));
        GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(ub2ub_node->GetOutDataAnchor(0), peer_in_anchor));
        GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(out_data_anchor, ub2ub_node->GetInDataAnchor(0)));
        ub2ub_node->attr.sched = top_cycle->node->attr.sched;
        ub2ub_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
        ub2ub_node->attr.api.type = ge::ApiType::kAPITypeCompute;
        ub2ub_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
        ub2ub_node->outputs[0].attr = top_cycle->node->outputs[0].attr;
        ub2ub_node->outputs[0].attr.buf = {};
        ub2ub_node->outputs[0].attr.que = {};
        idx++;
      }
    }

    vecout_set.erase(top_cycle);
    auto split_lists = FindOverlappingNodeSets({vecout_set.begin(), vecout_set.end()});
    if (!split_lists.empty()) {
      all_sets.insert(all_sets.end(), split_lists.begin(), split_lists.end());
    }
  }
  GE_ASSERT_GRAPH_SUCCESS(TopoSortByLoadPriority(graph), "Failed to do topologic for graph:[%s].",
                          graph.GetName().c_str());

  return ge::SUCCESS;
}

Status BufQueAllocator::TopoSortByLoadPriority(ge::AscGraph &graph) {
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(graph));
  std::unordered_set<ge::Node *> priority_sequences;
  for (const auto &node : graph.GetAllNodes()) {
    if (!ScheduleUtils::IsLoad(node) || node->GetOutDataNodes().size() > 1UL) {
      continue;
    }
    auto load_after = node->GetOutDataNodesPtr()[0];
    GE_ASSERT_NOTNULL(load_after);
    if (load_after->GetInDataNodesSize() == 1UL) {
      priority_sequences.insert(node->inputs[0].anchor.GetOwnerNodeBarePtr());
      priority_sequences.insert(node.get());
      priority_sequences.insert(node->GetOutDataNodesPtr()[0UL]);
    }
  }

  const auto func = [&priority_sequences](const ge::NodePtr &node1, const ge::NodePtr &node2) -> bool {
    bool is_node1_in_priority_seq = priority_sequences.find(node1.get()) != priority_sequences.end();
    bool is_node2_in_priority_seq = priority_sequences.find(node2.get()) != priority_sequences.end();
    if (is_node1_in_priority_seq && !is_node2_in_priority_seq) {
      return true;
    } else {
      return node1->GetOpDescBarePtr()->GetId() < node2->GetOpDescBarePtr()->GetId();
    }
  };

  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  compute_graph->TopologicalSorting(func);

  return ge::SUCCESS;
}
}  // namespace optimize

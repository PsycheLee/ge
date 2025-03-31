/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ascend_graph_parser.h"
#include <fstream>
#include <algorithm>
#include <stack>
#include <queue>
#include <climits>
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "att_const_values.h"
#include "util/thread_local_context.h"
#include "ascend_ir/ascend_ir_core/ascend_ir.h"

namespace att {
const std::string kInputNamePrefix = "_input_";
const std::string kOutputNamePrefix = "_output_";
const Expr kUBAlign = CreateExpr(32);

AxisPosition ConvertAxisType(const ge::Axis::Type &type) {
  static const std::map<ge::Axis::Type, AxisPosition> kAxisTypeMap = {
      {ge::Axis::kAxisTypeOriginal, AxisPosition::ORIGIN},   {ge::Axis::kAxisTypeBlockOuter, AxisPosition::OUTER},
      {ge::Axis::kAxisTypeBlockInner, AxisPosition::INNER}, {ge::Axis::kAxisTypeTileOuter, AxisPosition::OUTER},
      {ge::Axis::kAxisTypeTileInner, AxisPosition::INNER},  {ge::Axis::kAxisTypeMerged, AxisPosition::MERGED},
  };
  if (kAxisTypeMap.find(type) == kAxisTypeMap.end()) {
    GELOGE(FAILED, "Convert ascir axis type[%d] failed.", type);
    return AxisPosition::POSERR;
  }
  return kAxisTypeMap.at(type);
}

std::string DtypeToStr(ge::DataType dtype) {
  static const std::map<ge::DataType, std::string> kTypeName = {
      {ge::DT_FLOAT, "float32"},
      {ge::DT_FLOAT16, "float16"},
      {ge::DT_BF16, "bfloat16"},
      {ge::DT_UINT8, "uint8"},
  };
  if (kTypeName.find(dtype) == kTypeName.end()) {
    return "unknown";
  }
  return kTypeName.at(dtype);
}

// 当前所有形态的MemHardware转换关系是确定的，若未来需要按照形态区分，需要根据soc_version进行判断
Status GetPhyType(const ge::Position pos, ge::MemHardware &phy_type) {
  static const std::map<ge::Position, ge::MemHardware> kDefPosToPhy = {
      {ge::Position::kPositionGM, ge::MemHardware::kMemHardwareGM},
      {ge::Position::kPositionVecIn, ge::MemHardware::kMemHardwareUB},
      {ge::Position::kPositionVecOut, ge::MemHardware::kMemHardwareUB},
      {ge::Position::kPositionVecCalc, ge::MemHardware::kMemHardwareUB},
  };
  const auto iter = kDefPosToPhy.find(pos);
  if (iter == kDefPosToPhy.cend()) {
    GELOGE(PARAM_INVALID, "[Get][PhyType] failed, pos=%d", static_cast<int32_t>(pos));
    return PARAM_INVALID;
  }
  phy_type = iter->second;
  return SUCCESS;
}

Status SetAscGraphPhyType(const ge::AscGraph &graph) {
  for (auto node : graph.GetAllNodes()) {
    for (size_t i = 0; i < node->outputs().size(); i++) {
      GE_ASSERT_SUCCESS(GetPhyType(node->outputs[i].attr.mem.position, node->outputs[i].attr.mem.hardware));
    }
  }
  return SUCCESS;
}

// 获取所有轴对应的原始轴id
Status AscendGraphParser::ParserOriginAxis(const ge::AscGraph &graph) {
  std::queue<int64_t> axis_ids;
  int64_t cur_axis_id;

  for (auto &axis_info : graph.GetAllAxis()) {
    // 稀疏场景记录原始值和向量轴对应关系初始化
    GE_ASSERT_NOTNULL(axis_info, "Get sub axes failed.");
    if (axis_info->type == ge::Axis::kAxisTypeOriginal) {
      orig_to_first_vec_id_.emplace(axis_info->id, axis_info->id);
    }

    axis_ids.push(axis_info->id);
    while (axis_ids.size() > 0U) {
      cur_axis_id = axis_ids.front();
      axis_ids.pop();
      if (orig_axes_info_.find(cur_axis_id) != orig_axes_info_.end()) {  // 已经搜索过的直接拿过来用
        orig_axes_info_[axis_info->id].insert(orig_axes_info_[axis_info->id].end(),
                                              orig_axes_info_[cur_axis_id].begin(), orig_axes_info_[cur_axis_id].end());
        continue;
      }
      GE_ASSERT_SUCCESS(CheckAxisIdValid(cur_axis_id), "Invaild axis id [%ld]", cur_axis_id);
      if (axes_info_[cur_axis_id]->type == ge::Axis::kAxisTypeOriginal) {
        orig_axes_info_[axis_info->id].emplace_back(cur_axis_id);
      } else {
        for (uint32_t i = 0U; i < axes_info_[cur_axis_id]->from.size(); i++) {
          axis_ids.push(axes_info_[cur_axis_id]->from[i]);
        }
      }
    }
  }
  return SUCCESS;
}

Status AscendGraphParser::CheckAxisIdValid(const int64_t axis_id) {
  GE_ASSERT_TRUE(axes_info_.find(axis_id) != axes_info_.end(), "Invalid axid id [%ld].", axis_id);
  return SUCCESS;
}

Status AscendGraphParser::CheckAxisIdValid(std::vector<int64_t> &axis_ids) {
  for (auto &axis_id : axis_ids) {
    GE_ASSERT_TRUE(axes_info_.find(axis_id) != axes_info_.end(), "Invalid axid id [%ld].", axis_id);
  }
  return SUCCESS;
}

void AscendGraphParser::SaveTmpBufferInfos(std::map<int64_t, Expr>& max_tmp_buffers_map, std::vector<ge::TmpBuffer>& tmp_buffers) {
  std::map<int64_t, Expr> node_tmp_buffers_map;
  for (const auto &buffer : tmp_buffers) {
    const auto &iter = node_tmp_buffers_map.find(buffer.buf_desc.life_time_axis_id);
    if (iter == node_tmp_buffers_map.cend()) {
      node_tmp_buffers_map[buffer.buf_desc.life_time_axis_id] = buffer.buf_desc.size;
    } else {
      iter->second = iter->second + buffer.buf_desc.size;
    }
  }
  for (const auto &pair : node_tmp_buffers_map) {
    const Expr &buffer = pair.second;
    const auto &iter = max_tmp_buffers_map.find(pair.first);
    if (iter == max_tmp_buffers_map.cend()) {
      max_tmp_buffers_map[pair.first] = buffer;
    } else {
      max_tmp_buffers_map[pair.first] = ge::sym::Max(max_tmp_buffers_map[pair.first], buffer);
    }
  }
}

Status AscendGraphParser::ParserSchedInfo(const ge::AscGraph &graph) {
  for (auto &ax : graph.GetAllAxis()) {
    GE_ASSERT_NOTNULL(ax, "Get sub axes failed.");
    axes_info_[ax->id] = ax;  // 记录ascend ir轴信息便于后续搜索
  }

  uint32_t topo_idx = 0U;
  // 获取node调度信息
  std::map<int64_t, Expr> max_tmp_buffers_map;
  for (const auto &node : graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node, "Get graph node failed.");
    std::vector<ge::AxisPtr> axes;   // 记录调度轴
    std::vector<int64_t> block_dim;  // block outer的轴id
    bool loop_inside_flag = false;
    for (auto &axis_id : node->attr.sched.axis) {
      GE_ASSERT_SUCCESS(CheckAxisIdValid(axis_id), "Invaild axis id [%ld]", axis_id);
      if (axes_info_[axis_id]->type == ge::Axis::kAxisTypeBlockOuter) {
        block_dim.emplace_back(axis_id);
        continue;
      }
      if (!loop_inside_flag) {
        axes.emplace_back(axes_info_[axis_id]);
      }
      // 遍历到loop_axis停止
      if (axis_id == node->attr.sched.loop_axis) {
        loop_inside_flag = true;
      }
    }
    topo_order_node_[topo_idx] = node;
    ScheduleAttr sched_info = {axes, block_dim, topo_idx, node->attr.sched.loop_axis};
    graph_sched_info_.emplace(node, std::move(sched_info));
    topo_idx++;
    SaveTmpBufferInfos(max_tmp_buffers_map, node->attr.tmp_buffers);
  }
  Expr tmp_buffer_size = CreateExpr(0.0f);
  for (const auto &pair : max_tmp_buffers_map) {
    tmp_buffer_size = tmp_buffer_size + pair.second;
  }
  tuning_space_->tmp_buffer = tmp_buffer_size;
  return SUCCESS;
}

Status AscendGraphParser::CreateSubAxisInfo(const ge::AscGraph &graph) {
  std::vector<std::string> orig_name;
  for (auto &axis_info : graph.GetAllAxis()) {
    GE_ASSERT_NOTNULL(axis_info, "Get sub axes failed.");
    if (sub_axes_info_.find(axis_info->id) == sub_axes_info_.end()) {
      SubAxisPtr sub_axis_ptr = std::make_unique<SubAxis>();
      GE_ASSERT_NOTNULL(sub_axis_ptr, "Create sub axes failed.");
      ParserSubAxis(axis_info, sub_axis_ptr);
      if (orig_axes_info_.find(axis_info->id) != orig_axes_info_.end()) {
        for (auto &axis_id : orig_axes_info_[axis_info->id]) {
          if (axes_info_.find(axis_id) != axes_info_.end()) {
            orig_name.emplace_back(axes_info_[axis_id]->name);
          }
        }
      }
      sub_axis_ptr->orig_axis_name = orig_name;
      sub_axes_info_[axis_info->id] = std::move(sub_axis_ptr);
      orig_name.clear();
    }
  }
  for (auto &ax : graph.GetAllAxis()) {
    GE_ASSERT_NOTNULL(ax, "Get sub axes failed.");
    for (size_t i = 0U; i < ax->from.size(); i++) {
      parent_axes_info_[ax->id].push_back(ax->from[i]);
    }
  }
  //  BindMulticore属性传递到原始轴
  for (auto &axis_info : graph.GetAllAxis()) {
    GE_ASSERT_NOTNULL(axis_info, "Get sub axes failed.");
    if (sub_axes_info_[axis_info->id]->is_bind_multi_core) {
      for (auto &origin_axis : orig_axes_info_[axis_info->id]) {
        sub_axes_info_[origin_axis]->is_bind_multi_core = true;
      }
    }
  }
  MakeSubAxisRelation();
  return SUCCESS;
}

void AscendGraphParser::ParserSubAxis(const ge::AxisPtr &axis, SubAxisPtr &sub_axis_ptr) {
  auto name = axis->name;
  // 轴没有设置名字用轴id表示，轴id唯一
  if (name.empty()) {
    name += std::to_string(axis->id);
  }
  sub_axis_ptr->name = name;

  if ((axis->type == ge::Axis::kAxisTypeBlockInner) || (axis->type == ge::Axis::kAxisTypeBlockOuter)) {
    sub_axis_ptr->is_bind_multi_core = true;
  } else {
    sub_axis_ptr->is_bind_multi_core = false;
  }
  sub_axis_ptr->enable_pad = axis->allow_oversize_axis;
  sub_axis_ptr->enable_tail = axis->allow_unaligned_tail;
  sub_axis_ptr->axis_type = ConvertAxisType(axis->type);
  sub_axis_ptr->is_split = (sub_axis_ptr->axis_type == AxisPosition::OUTER);
  sub_axis_ptr->align = axis->align;
  sub_axis_ptr->repeat = axis->size;
}

void AscendGraphParser::MakeSubAxisRelation(void) {
  for (auto &sub : sub_axes_info_) {
    if (orig_axes_info_.find(sub.first) != orig_axes_info_.end()) {
      for (auto &axis_id : orig_axes_info_[sub.first]) {
        if (sub_axes_info_.find(axis_id) != sub_axes_info_.end()) {
          sub.second->orig_axis.emplace_back(sub_axes_info_[axis_id].get());
        }
      }
      for (auto &axis_id : parent_axes_info_[sub.first]) {
        if (sub_axes_info_.find(axis_id) != sub_axes_info_.end()) {
          sub.second->parent_axis.emplace_back(sub_axes_info_[axis_id].get());
        }
      }
    }
  }
}

Status AscendGraphParser::ConstructQueueContainer(const ge::AscTensorAttr &ascir_tensor_info) {
  if (queue_containers_.find(ascir_tensor_info.que.id) == queue_containers_.end()) {
    const std::string user_set_name = ascir_tensor_info.que.name;
    std::string name = user_set_name.empty() ? "Q" + std::to_string(ascir_tensor_info.que.id) : user_set_name;
    auto queue_ptr = ge::MakeShared<Queue>(name);
    GE_ASSERT_NOTNULL(queue_ptr, "Create queue failed.");
    queue_ptr->container_id = ascir_tensor_info.que.id;
    queue_ptr->buffer_num = ascir_tensor_info.que.buf_num;

    if (ascir_tensor_info.mem.hardware == ge::MemHardware::kMemHardwareGM) {
      queue_ptr->buf_location.emplace_back(HardwareDef::GM);
    } else {
      queue_ptr->buf_location.emplace_back(HardwareDef::UB);
      queue_ptr->align = kUBAlign;
    }
    queue_containers_[ascir_tensor_info.que.id] = queue_ptr;
  }
  return SUCCESS;
}

Status AscendGraphParser::ConstructBufferContainer(const ge::AscTensorAttr &ascir_tensor_info) {
  if (buf_containers_.find(ascir_tensor_info.buf.id) == buf_containers_.end()) {
    const std::string user_set_name = ascir_tensor_info.buf.name;
    std::string name = user_set_name.empty() ? "BUF" + std::to_string(ascir_tensor_info.buf.id) : user_set_name;
    auto buf_ptr = ge::MakeShared<Buf>(name);
    GE_ASSERT_NOTNULL(buf_ptr, "Create buffer failed.");
    buf_ptr->container_id = ascir_tensor_info.buf.id;
    if (ascir_tensor_info.mem.hardware == ge::MemHardware::kMemHardwareGM) {
      buf_ptr->buf_location.emplace_back(HardwareDef::GM);
    } else {
      buf_ptr->buf_location.emplace_back(HardwareDef::UB);
      buf_ptr->align = kUBAlign;
    }
    buf_containers_[ascir_tensor_info.buf.id] = buf_ptr;
  }
  return SUCCESS;
}

Status AscendGraphParser::ConstructGlobalContainer(const ge::AscTensorAttr &ascir_tensor_info) {
  GE_ASSERT_TRUE(ascir_tensor_info.mem.hardware == ge::MemHardware::kMemHardwareGM,
                 "Hardware for workspace should be MEM_HARDWARE_GM.");
  auto location = HardwareDef::GM;
  if (global_containers_.find(location) == global_containers_.end()) {
    std::string name = "GlobalContainer-GM";
    auto container_ptr = ge::MakeShared<GlobalCache>(name);
    GE_ASSERT_NOTNULL(container_ptr, "Create global cache failed.");
    container_ptr->container_id = ascir_tensor_info.opt.reuse_id;
    container_ptr->buf_location.emplace_back(location);
    global_containers_[location] = container_ptr;
  }
  return SUCCESS;
}

Status AscendGraphParser::ParseTensorMemInfo(const ge::AscTensorAttr &ascir_tensor_info, std::string &node_type,
                                             const TensorPtr &tensor) {
  ContainerPtr container;
  if (ascir_tensor_info.mem.alloc_type == ge::AllocType::kAllocTypeQueue) {
    GE_ASSERT_SUCCESS(ConstructQueueContainer(ascir_tensor_info), "Construct queue failed.");
    container = queue_containers_[ascir_tensor_info.que.id];
    container->allocated_tensors.emplace_back(tensor);
    auto tqueue = static_cast<Queue *>(container.get());
    tqueue->buffer_num =
        (tqueue->buffer_num > ascir_tensor_info.que.buf_num) ? tqueue->buffer_num : ascir_tensor_info.que.buf_num;
  } else if (ascir_tensor_info.mem.alloc_type == ge::AllocType::kAllocTypeBuffer) {
    GE_ASSERT_SUCCESS(ConstructBufferContainer(ascir_tensor_info), "Construct buffer failed.");
    container = buf_containers_[ascir_tensor_info.buf.id];
    container->allocated_tensors.emplace_back(tensor);
  } else if (ascir_tensor_info.mem.alloc_type == ge::AllocType::kAllocTypeGlobal) {
    if (node_type == kNodeWorkspaceWithInput || node_type == kNodeWorkspace) {
      GE_ASSERT_TRUE(ascir_tensor_info.mem.hardware == ge::MemHardware::kMemHardwareGM,
                     "Hardware for workspace should be MEM_HARDWARE_GM.");
      GE_ASSERT_SUCCESS(ConstructGlobalContainer(ascir_tensor_info), "Construct global container failed.");
      container = global_containers_[HardwareDef::GM];
      container->allocated_tensors.emplace_back(tensor);
    }
  } else {
    GELOGW("Mem alloc type[%d].", static_cast<int32_t>(ascir_tensor_info.mem.alloc_type));
  }
  if (container != nullptr) {
    for (const auto &axis_id : ascir_tensor_info.vectorized_axis) {
      for (const auto &buf_scope : container->buf_location) {
        tuning_space_->related_scopes[sub_axes_info_[axis_id].get()].insert(buf_scope);
      }
    }
  }

  if ((container != nullptr) && (ascir_tensor_info.opt.reuse_id != ge::kIdNone)) {
    combined_tensors_[container][ascir_tensor_info.opt.reuse_id].emplace_back(tensor);
  }
  if (container == nullptr) {
    GELOGW("Tensor [%s] container not get.", tensor->name.c_str());
  } else {
    GELOGD("Get tensor [%s] container [%s][%d] success.", tensor->name.c_str(), container->name.c_str(),
            container->container_id);
  }
  return SUCCESS;
}

void AscendGraphParser::ParseTensorOrigIdx(TensorPtr &tensor) {
  for (int32_t i = static_cast<int32_t>(tensor->orig_idx.size()) - 1; i >= 0; i--) {
    if ((i > 0) && (tensor->orig_idx[i] <= tensor->orig_idx[i - 1])) {
      int64_t idx = tensor->orig_idx[i];
      for (int32_t j = 0; j < i; j++) {
        if (tensor->orig_idx[j] == idx) {
          tensor->orig_idx[j] = i - tensor->orig_idx.size();
        }
      }
    }
    if (tensor->orig_idx[i] > 0) {
      tensor->orig_idx[i] = i - tensor->orig_idx.size();
    }
  }
}

void AscendGraphParser::SetContinuesStrides(TensorPtr &tensor, ge::AscTensorAttr &tensor_attr) {
  GELOGD("tensor [%s] repeat size : %zu", tensor->name.c_str(), tensor->repeat.size());
  if (!tensor_attr.vectorized_strides.empty()) {
    tensor->stride.clear();
    for (auto &stride : tensor_attr.vectorized_strides) {
      tensor->stride.emplace_back(stride);
    }
  } else {  // 当tensor没有设置vectorized_strides时，根据repeat计算stride
    std::vector<Expr> new_stride;
    if (tensor->repeat.size() < 2U) {
      return;
    }
    new_stride.resize(tensor->stride.size());
    bool set_innerest_strde{false};
    int32_t pre_no_zero_index;  // 记录上一个非0 stride的子轴
    for (int32_t i = (static_cast<int32_t>(tensor->repeat.size()) - 1); i >= 0; --i) {
      // stride为0的维度， stride不修改
      if (tensor->stride[i] == 0) {
        new_stride[i] = tensor->stride[i];
        continue;
      }
      // 从内到外遇到第一个stride非0的子轴，其stride设置为1
      if (!set_innerest_strde) {
        Expr last_dim_size = ge::sym::kSymbolOne;
        new_stride[i] = last_dim_size;
        set_innerest_strde = true;
        pre_no_zero_index = i;
        continue;
      }
      Expr stride_size = ge::sym::Mul(tensor->repeat[pre_no_zero_index], tensor->stride[pre_no_zero_index]);
      new_stride[i] = stride_size;
      pre_no_zero_index = i;
    }
    tensor->stride = new_stride;
  }
  return;
}

Status AscendGraphParser::ParseTensorDims(TensorPtr &tensor, ge::AscTensorAttr &tensor_attr) {
  std::unordered_map<int64_t, int64_t> axis_id_to_index;
  for (size_t i = 0u; i < tensor_attr.axis.size(); i++) {
    axis_id_to_index[tensor_attr.axis[i]] = i;
  }
  for (auto &axis_id : tensor_attr.vectorized_axis) {
    // vectorized轴必须要在tensor轴中，不在需要报错。
    auto axis_index_iter = axis_id_to_index.find(axis_id);
    GE_ASSERT_TRUE(axis_index_iter != axis_id_to_index.end(),
                   "Vectorized axis[%ld] not in tensor axis, tensor info is %s.", axis_id, tensor->ToString().c_str());
    auto axis_index = axis_index_iter->second;
    auto axis_repeat = tensor_attr.repeats[axis_index];
    auto axis_stride = tensor_attr.strides[axis_index];
    tensor->repeat.emplace_back(axis_repeat);
    tensor->stride.emplace_back(axis_stride);
    tensor->dim_info.emplace_back(sub_axes_info_[axis_id].get());
    if (tensor->orig_idx.size() < tensor->repeat.size()) {
      tensor->orig_idx.emplace_back(axis_index);
    }
  }
  // 处理tensor的strides
  SetContinuesStrides(tensor, tensor_attr);
  if (tensor->stride.size() != tensor->dim_info.size()) {
    GELOGE(FAILED, "Tenosr [%s] stride num[%lu] not equal to dim info num[%lu].", tensor->name.c_str(),
            tensor->stride.size(), tensor->dim_info.size());
    return FAILED;
  }
  return SUCCESS;
}

Status AscendGraphParser::GetTensorAxes(TensorPtr &tensor, ge::AscTensorAttr &tensor_attr, const ge::AscGraph &graph) {
  (void)graph;
  // 获取vectorized轴之外包含stride==0的repeat信息
  if (tensor_attr.vectorized_axis.size() == 0U) {
    GELOGW("Get tensor [%s] vectorized axis num==0.", tensor->name.c_str());
    return SUCCESS;
  }
  auto res = ParseTensorDims(tensor, tensor_attr);
  GE_ASSERT_SUCCESS(res, "Parse tensor dims failed.");
  ParseTensorOrigIdx(tensor);
  return SUCCESS;
}

Status AscendGraphParser::GetTensorAttrs(const ge::AscNodePtr &node, const TensorPtr &tensor, size_t id, bool input) {
  std::string node_type = node->GetType();
  if (input) {
    GE_ASSERT_TRUE(id < node->inputs.Size(), "Get tensor [%zu] info failed.", id);
    auto &ascir_tensor_info = node->inputs[id].attr;
    GE_ASSERT_SUCCESS(ParseTensorMemInfo(ascir_tensor_info, node_type, tensor), "Parse tensor info failed.");
  } else {
    GE_ASSERT_TRUE(id < node->outputs().size(), "Get tensor [%zu] info failed.", id);
    auto &ascir_tensor_info = node->outputs[id].attr;
    GE_ASSERT_SUCCESS(ParseTensorMemInfo(ascir_tensor_info, node_type, tensor), "Parse tensor info failed.");
  }
  return SUCCESS;
}

Status AscendGraphParser::SetAxisPriority(const ge::AscGraph &graph) {
  std::vector<SubAxis *> dims;
  for (auto &node : tuning_space_->node_infos) {
    auto dim_size = 0U;
    for (auto &input : node.inputs) {
      if (input->dim_info.size() > dim_size) {
        dims = input->dim_info;
      }
    }
    for (auto &output : node.outputs) {
      if (output->dim_info.size() > dim_size) {
        dims = output->dim_info;
      }
    }
    if (dims.size() > 0U) {
      // 最后一个向量轴
      auto innerest_dim = dims.back();
      innerest_dim->is_node_innerest_dim = true;
    }
  }

  std::unordered_map<int64_t, int64_t> innest_axis;
  for (const auto &node : graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node, "Get graph node failed.");
    innest_axis.clear();
    for (auto &axis_id : node->attr.sched.axis) {
      if (orig_axes_info_.find(axis_id) != orig_axes_info_.end()) {
        for (auto &orig_axis : orig_axes_info_[axis_id]) {
          innest_axis[orig_axis] = axis_id;
        }
      }
    }
    // 原始轴的最内轴，搜索轴初始值设置为最大值（原始轴的大小）
    for (auto &axis_id : innest_axis) {
      if (sub_axes_info_.find(axis_id.second) != sub_axes_info_.end()) {
        sub_axes_info_[axis_id.second]->is_last = true;
      }
    }
  }
  return SUCCESS;
}

// 通过输出获取当前节点单次执行涉及到的轴的范围
std::vector<int64_t> GetNodeVectorizedAxis(const ge::AscNodePtr &ge_node, int64_t loop_axis_id) {
  std::vector<int64_t> total_vectorized_axis;
  for (size_t out_id = 0U; out_id < ge_node->outputs().size(); out_id++) {
    auto &output_tensor = ge_node->outputs[out_id].attr;
    if (output_tensor.vectorized_axis.empty()) {
      continue;
    }
    bool inside_loop_flag{false};
    std::vector<int64_t> vectorized_axis_ids;
    for (auto &axis_id : output_tensor.vectorized_axis) {
      if (inside_loop_flag) {
        vectorized_axis_ids.emplace_back(axis_id);
      }
      if (axis_id == loop_axis_id) {
        inside_loop_flag = true;
      }
    }
    // 在vectorized_axis中找不到loop_axis，默认vecotrized_axis中所有轴都是单次执行涉及到的轴
    if (!inside_loop_flag) {
      vectorized_axis_ids = output_tensor.vectorized_axis;
    }
    // 取所有输出节点vectorized_axis并集
    for (auto &axis_id : vectorized_axis_ids) {
      if (std::find(total_vectorized_axis.begin(), total_vectorized_axis.end(), axis_id) ==
          total_vectorized_axis.end()) {
        total_vectorized_axis.emplace_back(axis_id);
      }
    }
  }
  return total_vectorized_axis;
}

Status AscendGraphParser::ParserNodeOutputInfos(const ge::AscNodePtr &ge_node, const ge::AscGraph &graph,
                                                NodeInfo &node_info) {
  uint32_t depth = 0U;
  for (size_t out_id = 0U; out_id < ge_node->outputs().size(); out_id++) {
    // 取vectorized axis作为tensor dim, 认为vectorized axis的size才会占用local buffer
    auto &output_tensor = ge_node->outputs[out_id].attr;
    GE_ASSERT_SUCCESS(CheckAxisIdValid(output_tensor.vectorized_axis), "Invaild axis id.");
    GE_ASSERT_SUCCESS(CheckAxisIdValid(output_tensor.axis), "Invaild axis id.");
    // 向量轴为空不需要创建tensor
    if (output_tensor.vectorized_axis.empty()) {
      GELOGD("Node [%s] output [%zu] output vectorized size empty.", node_info.name.c_str(), out_id);
      continue;
    }
    TensorPtr tensor = ge::MakeShared<Tensor>();
    GE_ASSERT_NOTNULL(tensor, "Create tensor failed.");
    tensor->name = ge_node->GetName() + kOutputNamePrefix + std::to_string(out_id);
    auto data_type = ge_node->outputs[out_id].attr.dtype;
    GELOGD("Get node [%s] output[%zu] output datatype [%s] name[%s]", node_info.name.c_str(), out_id,
            DtypeToStr(data_type).c_str(), tensor->name.c_str());

    tensor->owner_node = ge_node->GetName();
    tensor->data_type = DtypeToStr(data_type);
    tensor->data_type_size = ge::GetSizeByDataType(data_type);
    if (output_tensor.mem.hardware == ge::MemHardware::kMemHardwareGM) {
      tensor->loc = HardwareDef::GM;
    } else if (output_tensor.mem.hardware == ge::MemHardware::kMemHardwareUB) {
      tensor->loc = HardwareDef::UB;
    }

    GE_ASSERT_SUCCESS(GetTensorAxes(tensor, output_tensor, graph), "Get tensor size[%s] failed.",
                       tensor->name.c_str());
    GE_ASSERT_SUCCESS(GetTensorAttrs(ge_node, tensor, out_id, false), "Get node[%s] output [%zu] attrs failed.",
                       node_info.name.c_str(), out_id);

    if (output_tensor.mem.alloc_type == ge::AllocType::kAllocTypeQueue) {
      depth = depth > output_tensor.que.depth ? depth : output_tensor.que.depth;
    }
    node_info.depth = depth;
    node_info.outputs.emplace_back(tensor);
    tensor_info_.emplace(tensor->name, tensor);
  }
  return SUCCESS;
}

void AscendGraphParser::UpdateTensorLocType(const ge::AscNodePtr &ge_node, size_t &in_id, TensorPtr &tensor) {
  auto peer_out = ge_node->GetInDataAnchor(in_id)->GetPeerOutAnchor();
  auto &input_tensor = ge_node->inputs[in_id].attr;

  if (input_tensor.mem.hardware == ge::MemHardware::kMemHardwareGM) {
    tensor->loc = HardwareDef::GM;
  } else if (input_tensor.mem.hardware == ge::MemHardware::kMemHardwareUB) {
    tensor->loc = HardwareDef::UB;
  }
}

Status AscendGraphParser::ParserNodeInputInfos(const ge::AscNodePtr &ge_node, const ge::AscGraph &graph,
                                               NodeInfo &node_info) {
  uint32_t depth = 0U;

  for (size_t in_id = 0U; in_id < ge_node->inputs.Size(); in_id++) {
    auto &input_tensor = ge_node->inputs[in_id].attr;
    GE_ASSERT_SUCCESS(CheckAxisIdValid(input_tensor.vectorized_axis), "Invaild axis id.");
    GE_ASSERT_SUCCESS(CheckAxisIdValid(input_tensor.axis), "Invaild axis id.");
    TensorPtr tensor = ge::MakeShared<Tensor>();
    GE_ASSERT_NOTNULL(tensor, "Create tensor failed.");
    tensor->name = ge_node->GetName() + kInputNamePrefix + std::to_string(in_id);
    auto data_type = ge_node->inputs[in_id].attr.dtype;
    GELOGD("Get node [%s] input[%zu] datatype [%s] name[%s]", node_info.name.c_str(), in_id,
            DtypeToStr(data_type).c_str(), tensor->name.c_str());
    // 取vectorized axis作为tensor dim, 认为vectorized axis的size才会占用local buffer
    GE_ASSERT_SUCCESS(GetTensorAxes(tensor, ge_node->inputs[in_id].attr, graph), "Get tensor size[%s] failed.",
                       tensor->name.c_str());

    // 只有data类型的输入 tensor才有mem信息
    auto peer_out = ge_node->GetInDataAnchor(in_id)->GetPeerOutAnchor();
    if (peer_out != nullptr) {
      if (peer_out->GetOwnerNode()->GetType() == kNodeData) {
        GE_ASSERT_SUCCESS(GetTensorAttrs(ge_node, tensor, in_id, true), "Get node[%s] input [%zu] attrs failed.",
                           node_info.name.c_str(), in_id);
      }
      tensor->node_type = peer_out->GetOwnerNode()->GetType();
    }
    tensor->owner_node = ge_node->GetName();
    tensor->data_type = DtypeToStr(data_type);

    UpdateTensorLocType(ge_node, in_id, tensor);

    tensor->data_type_size = ge::GetSizeByDataType(data_type);
    if (input_tensor.mem.alloc_type == ge::AllocType::kAllocTypeQueue) {
      depth = depth > input_tensor.que.depth ? depth : input_tensor.que.depth;
    }
    node_info.depth = depth;
    node_info.inputs.emplace_back(tensor);
  }
  return SUCCESS;
}

void AscendGraphParser::UpdateContainer(ContainerPtr &container, const int32_t new_id) {
  auto &ori_id = container->container_id;
  if (combined_tensors_.find(container) != combined_tensors_.end()) {
    for (auto &tensors : combined_tensors_[container]) {
      std::vector<TensorPtr> tensor_list;
      for (const auto &tensor : tensors.second) {
        if (std::find(tensor_list.begin(), tensor_list.end(), tensor) == tensor_list.end()) {
          tensor_list.emplace_back(tensor);
        }
      }
      // 如果共存节点只有1，那么当前tensor会占用两份空间，例如ping/pong
      if (tensor_list.size() == 1U) {
        tensor_list.emplace_back(tensor_list[0]);
      }
      container->coexist_tensors.emplace_back(std::move(tensor_list));
    }
  }
  ori_id = new_id;
  for (auto &tensor : container->allocated_tensors) {
    tensor->resource_id = ori_id;
  }
}

Status AscendGraphParser::ConvertNodeInfos(const ge::AscNodePtr &ge_node, const ScheduleAttr &attrs,
                                           const ge::AscGraph &graph) {
  static const std::map<ge::ComputeUnit, std::string> kUnitMap = {
    {ge::ComputeUnit::kUnitNone, "UnitNone"}, {ge::ComputeUnit::kUnitMTE1, "UnitMTE1"},
    {ge::ComputeUnit::kUnitMTE2, "UnitMTE2"}, {ge::ComputeUnit::kUnitMTE3, "UnitMTE3"},
    {ge::ComputeUnit::kUnitScalar, "UnitScalar"},  {ge::ComputeUnit::kUnitVector, "UnitVector"},
    {ge::ComputeUnit::kUnitCube, "UnitCube"},  {ge::ComputeUnit::kUnitInvalid, "UnitInvalid"},
  };
  NodeInfo node_info;
  node_info.name = ge_node->GetName();
  node_info.node_type = ge_node->GetType();
  if (kUnitMap.find(ge_node->attr.api.unit) == kUnitMap.end()) {
    node_info.node_unit = "UnitInvalid";
  } else {
    node_info.node_unit = kUnitMap.at(ge_node->attr.api.unit);
  }
  node_info.trans_config = "";

  int64_t loop_axis = attrs.loop_axis_id;

  GE_ASSERT_SUCCESS(ParserNodeOutputInfos(ge_node, graph, node_info), "Parser node output info failed.");
  GE_ASSERT_SUCCESS(ParserNodeInputInfos(ge_node, graph, node_info), "Parser node input info failed.");

  for (const auto &axis_info : attrs.sched_axis_info) {
    if (sub_axes_info_.find(axis_info->id) != sub_axes_info_.end()) {
      node_info.loop_axes.emplace_back(sub_axes_info_[axis_info->id].get());
    }
  }
  auto vectorized_axis_ids = GetNodeVectorizedAxis(ge_node, loop_axis);
  for (const auto &axis_info : vectorized_axis_ids) {
    auto sub_axis_iter = sub_axes_info_.find(axis_info);
    if (sub_axis_iter != sub_axes_info_.end()) {
      node_info.in_loop_axes.emplace_back(sub_axis_iter->second.get());
    }
  }
  tuning_space_->node_infos.emplace_back(node_info);
  return SUCCESS;
}

void AscendGraphParser::AssembleTensorInfos() {
  GELOGD("Assemble tensor info start.");
  uint32_t container_id = 0U;
  for (auto &container : queue_containers_) {
    UpdateContainer(container.second, container_id);
    tuning_space_->containers.emplace_back(container.second);
    container_id++;
  }
  for (auto &container : buf_containers_) {
    UpdateContainer(container.second, container_id);
    tuning_space_->containers.emplace_back(container.second);
    container_id++;
  }
  for (auto &container : global_containers_) {
    UpdateContainer(container.second, container_id);
    tuning_space_->global_containers.emplace_back(container.second);
    container_id++;
  }
  GELOGD("Assemble tensor info success.");
}

Status AscendGraphParser::ParserBlockDimInfo() {
  std::vector<std::vector<int64_t>> visited;
  std::vector<int64_t> block_info;

  for (auto &node_order : topo_order_node_) {
    auto &node = node_order.second;
    if (graph_sched_info_.find(node) == graph_sched_info_.end()) {
      continue;
    }
    block_info = graph_sched_info_[node].block_out_dim_info;
    if (block_info.empty()) {
      continue;
    }
    std::sort(block_info.begin(), block_info.end());
    if (find(visited.begin(), visited.end(), block_info) != visited.end()) {
      continue;
    }
    visited.emplace_back(block_info);
  }
  for (auto &block_ids : visited) {
    std::vector<SubAxis *> sub_axes;
    for (auto &block_id : block_ids) {
      GE_ASSERT_NOTNULL(sub_axes_info_[block_id], "Get sub axis info failed.");
      sub_axes.emplace_back(sub_axes_info_[block_id].get());
    }
    tuning_space_->block_dims.emplace_back(sub_axes);
  }
  return SUCCESS;
}

void AscendGraphParser::ParserOptionalInfos(const ge::AscGraph &graph) {
  (void)graph;
}

Status AscendGraphParser::CheckGraphInputInfos() {
  uint32_t axis_map_num = 0U;
  uint32_t origin_var_axis_num = 0U;
  for (auto &pair : sub_axes_info_) {
    if ((pair.second->axis_type == AxisPosition::ORIGIN) && 
        (!pair.second->repeat.IsConstExpr())) {
      origin_var_axis_num++;
      if (!pair.second->axis_continuous_map.empty()) {
        axis_map_num++;
      } else {
        GELOGI("Axis [%s] not set input map info.", pair.second->name.c_str());
      }
    }
  }
  if ((axis_map_num != 0U) && (axis_map_num != origin_var_axis_num)) {
    GELOGE(FAILED, "Some axis not set input map info.");
    return FAILED;
  }
  return SUCCESS;
}

Status AscendGraphParser::ParserInputNodeAttr(const std::shared_ptr<ge::AscNode> &node, int32_t &index,
                                              std::vector<std::vector<int64_t>> &axis_continuous_map, int32_t &format) {
  // TTODO:目前如axis_continuous_map在内的attr参数的接口缺失
  ge::GeAttrValue attr_value;
  int64_t index_value = -1;
  (void)node->GetOpDesc()->GetAttr("index", attr_value);
  attr_value.GetValue<int64_t>(index_value);
  index = static_cast<int32_t>(index_value);
  (void)node->GetOpDesc()->GetAttr("axis_continuous_map", attr_value);
  attr_value.GetValue<std::vector<std::vector<int64_t>>>(axis_continuous_map);
  int64_t format_value = -1;
  (void)node->GetOpDesc()->GetAttr("format", attr_value);
  attr_value.GetValue<int64_t>(format_value);
  format = static_cast<int32_t>(format_value);
  GELOGI("Input node [%s] index [%d], format [%d].", node->GetName().c_str(), index, format);
  return SUCCESS;
}

Status AscendGraphParser::ParserGraphInputInfos(const ge::AscGraph &graph) {
  for (const auto &node : graph.GetInputNodes()) {
    GE_ASSERT_NOTNULL(node, "Get graph node failed.");
    GELOGI("Start parse input nodes of graph %s", graph.GetName().c_str());
    GE_ASSERT_TRUE(node->outputs().size() == 1U, "Input node [%s] output only one.", node->GetName().c_str());
    int32_t index = -1;
    std::vector<std::vector<int64_t>> axis_continuous_map;
    int32_t format = -1;
    GE_ASSERT_SUCCESS(ParserInputNodeAttr(node, index, axis_continuous_map, format), "parser input node %s failed",
                       node->GetNamePtr());
    if (axis_continuous_map.empty()) {
      continue;
    }
    GE_ASSERT_TRUE(index >= 0, "Get input %s index %d failed, please set input index in ascend graph",
                   node->GetNamePtr(), index);
    auto &input_atts = tuning_space_->graph_input_infos.input_atts;
    GE_ASSERT_TRUE(input_atts.find(index) == input_atts.end(), "Input node [%s] have same index [%d].",
                   node->GetName().c_str(), index);
    auto &output_tensor = node->outputs[0U].attr;
    auto sched_axis = node->attr.sched.axis;
    if (sched_axis.empty()) {  // 输入节点没有切分的场景
      sched_axis = output_tensor.axis;
    }
    GE_ASSERT_TRUE(sched_axis.size() == axis_continuous_map.size(),
                   "Input node [%s] axis size %zu not same continuous map size %zu.", node->GetName().c_str(),
                   sched_axis.size(), axis_continuous_map.size());
    InputTensor tensor_info{};
    tensor_info.data_type = static_cast<int32_t>(output_tensor.dtype);
    tensor_info.format = format;
    input_atts[static_cast<uint32_t>(index)] = tensor_info;
    for (auto idx = 0U; idx < sched_axis.size(); idx++) {
      auto axis_id = sched_axis[idx];
      GE_ASSERT_SUCCESS(CheckAxisIdValid(axis_id), "Invaild axis id [%ld]", axis_id);
      GE_ASSERT_TRUE(sub_axes_info_[axis_id]->axis_type == AxisPosition::ORIGIN,
                     "Input node [%s] axis must is original.", node->GetName().c_str());
      // 范围值最多不能超过两个
      GE_ASSERT_TRUE(axis_continuous_map[idx].size() <= 2U, "Input node [%s] axis [%s] map setting error.",
                     node->GetName().c_str(), sub_axes_info_[axis_id]->name.c_str());
      if ((axis_continuous_map[idx].size() == 1U) &&
          (axis_continuous_map[idx][0] == std::numeric_limits<int64_t>::max())) {
        continue;
      }
      sub_axes_info_[axis_id]->axis_continuous_map[static_cast<uint32_t>(index)] = axis_continuous_map[idx];
    }
  }
  return SUCCESS;
}

Status AscendGraphParser::ConvertToTuningSpace(const ge::AscGraph &graph) {
  for (auto &node_order : topo_order_node_) {
    auto &node = node_order.second;
    auto node_iter = graph_sched_info_.find(node);
    if (node_iter == graph_sched_info_.end()) {
      continue;
    }
    const auto &sched_attrs = node_iter->second;
    GE_ASSERT_SUCCESS(ConvertNodeInfos(node, sched_attrs, graph), "Parse node info failed.");
  }

#ifdef OPEN_SPARSE
  // sparse场景
  GetAxisInfoForSparse();
  GE_ASSERT_SUCCESS(ParserSparseInfos(graph), "Parse sparse info failed.");
#endif

  GE_ASSERT_SUCCESS(ParserBlockDimInfo(), "Parse block dim info failed.");
  AssembleTensorInfos();
  SetAxisPriority(graph);
  ParserOptionalInfos(graph);
  GE_ASSERT_SUCCESS(ParserGraphInputInfos(graph), "Parser graph input info failed.");
  GE_ASSERT_SUCCESS(CheckGraphInputInfos(), "Graph input info setting failed.");
  for (auto &pair : sub_axes_info_) {
    GELOGI("Axis id[%lu], info [%s]", pair.first, pair.second->ToString().c_str());
    tuning_space_->sub_axes.emplace_back(std::move(pair.second));
  }
  return SUCCESS;
}

#ifdef OPEN_SPARSE
void AscendGraphParser::FIndOrigAxisFirstVecAxis(std::vector<int64_t> &vec) {
  // 理论上耗时可以压缩，这边先不做优化
  std::unordered_map<int64_t, bool> axis_status;
  for (auto &pair : orig_to_first_vec_id_) {
    axis_status[pair.first] = true;
  }
  // 一个原始轴出现在第一个vectorized轴id
  for (auto &axis_id : vec) {
    for (auto &orig_id : orig_axes_info_[axis_id]) {
      if (axis_status[orig_id]) {
        if ((orig_id == orig_to_first_vec_id_[orig_id]) ||
            (find(vec.begin(), vec.end(), orig_to_first_vec_id_[orig_id]) != vec.end())) {
          if (ConvertAxisType(axes_info_[axis_id]->type) == AxisPosition::OUTER) {
            orig_to_first_vec_id_[orig_id] = axes_info_[axis_id]->from[0];
          } else {
            orig_to_first_vec_id_[orig_id] = axis_id;
          }
        }
        axis_status[orig_id] = false;
      }
    }
  }
}

void AscendGraphParser::GetAxisInfoForSparse() {
  for (auto &node_order : topo_order_node_) {
    auto node = node_order.second;
    if ((node->GetType() == kNodeData) || (node->GetType() == kNodeWorkspace) || (node->GetType() == kNodeTbufData)) {
      continue;
    }
    for (size_t in_id = 0U; in_id < node->inputs.Size(); in_id++) {
      auto &input_tensor = node->inputs[in_id];
      FIndOrigAxisFirstVecAxis(input_tensor.vectorized_axis);
    }
    for (size_t out_id = 0U; out_id < node->outputs().size(); out_id++) {
      auto output_tensor = node->outputs[out_id];
      FIndOrigAxisFirstVecAxis(output_tensor.vectorized_axis);
    }
    break;
  }
}

Status AscendGraphParser::ParserSparseInfos(const ge::AscGraph &graph) {
  auto sparse_info = graph.sparse();
  int64_t sparse_group = sparse_info.size();

  if (sparse_group > 1) {
    GELOGE(FAILED, "Only support 1 group of sparse axis!");
    return FAILED;
  }
  auto sparse_val = sparse_info[0];
  if (sparse_val.type != ge::Sparse::SPARSE_TYPE_OBLIQUE_BAND) {
    GELOGE(FAILED, "Only support SPARSE_TYPE_OBLIQUE_BAND!");
    return FAILED;
  }

  auto pre_axis = sparse_val.value.ob.pre;
  auto next_axis = sparse_val.value.ob.next;
  GE_ASSERT_SUCCESS(CheckAxisIdValid(pre_axis.id), "Invaild axis id [%ld]", pre_axis.id);
  GE_ASSERT_SUCCESS(CheckAxisIdValid(next_axis.id), "Invaild axis id [%ld]", next_axis.id);
  if ((axes_info_[pre_axis.id]->type != ge::Axis::kAxisTypeOriginal) &&
      (axes_info_[next_axis.id]->type != ge::Axis::kAxisTypeOriginal)) {
    GELOGE(FAILED, "The sparse axis is not an original axis!");
    return FAILED;
  }
  sub_axes_info_[pre_axis.id]->sparse_group.sparse_type = 1;
  sub_axes_info_[pre_axis.id]->sparse_group.group_id = 0;
  sub_axes_info_[pre_axis.id]->sparse_group.sparse_idx = 0;
  Expr size = pre_axis.position;
  sub_axes_info_[pre_axis.id]->sparse_group.token = (IsValid(size)) ? Str(size) : "";
  sub_axes_info_[next_axis.id]->sparse_group.sparse_type = 1;
  sub_axes_info_[next_axis.id]->sparse_group.group_id = 0;
  sub_axes_info_[next_axis.id]->sparse_group.sparse_idx = 1;
  size = next_axis.position;
  sub_axes_info_[next_axis.id]->sparse_group.token = (IsValid(size)) ? Str(size) : "";

  for (auto &pair : orig_to_first_vec_id_) {
    Expr repeat = sub_axes_info_[pair.second]->repeat;
    sub_axes_info_[pair.first]->basic = (IsValid(repeat)) ? Str(repeat) : "";
  }
  return SUCCESS;
}
#endif

Status AscendGraphParser::GraphParser(const ge::AscGraph &graph) {
  GE_ASSERT_SUCCESS(SetAscGraphPhyType(graph));
  GE_ASSERT_SUCCESS(ParserSchedInfo(graph), "Parser sched info failed.");
  GE_ASSERT_SUCCESS(ParserOriginAxis(graph), "Parser origin axis info failed.");
  GE_ASSERT_SUCCESS(CreateSubAxisInfo(graph), "Create sub axis info failed.");
  GE_ASSERT_SUCCESS(ConvertToTuningSpace(graph), "Construct tuning space from infos failed");
  std::string dump_debug_info;
  if (GetThreadLocalContext().GetOption(kDumpDebugInfo, dump_debug_info) != SUCCESS) {
    return SUCCESS;
  }
  std::ofstream tuning_space_file(dump_debug_info.back() == '/' ? dump_debug_info + "tuning_space.json"
                                                                : dump_debug_info + "/" + "tuning_space.json",
                                  std::ios::trunc);
  if (tuning_space_file.is_open()) {
    tuning_space_file << TuningSpacePrint();
    tuning_space_file.close();
  }
  return SUCCESS;
}

std::string AscendGraphParser::TuningSpacePrint(const NodeInfo &node_info) {
  std::ostringstream oss;
  Expr size = CreateExpr(1U);
  for (auto &loop_axis : node_info.loop_axes) {
    size = ge::sym::Mul(size, loop_axis->repeat);
  }
  std::string loop_times = (IsValid(size)) ? Str(size) : "";
  oss << "NodeInfo{\n";
  oss << "name: \"" << node_info.name << "\", ";
  oss << "node_type: \"" << node_info.node_type << "\", ";
  oss << "trans_config: \"" << node_info.trans_config << "\", ";
  oss << "loop_times: " << loop_times << ", ";
  oss << "depth: " << node_info.depth << ", ";
  if (!node_info.inputs.empty()) {
    oss << "inputs: {";
    for (const auto &tensor : node_info.inputs) {
      oss << tensor->name << ", ";
    }
    oss << "}, ";
  }
  if (!node_info.outputs.empty()) {
    oss << "outputs: {";
    for (const auto &tensor : node_info.outputs) {
      oss << tensor->name << ", ";
    }
    oss << "}, ";
  }
  return oss.str();
}

std::string AscendGraphParser::TuningSpacePrint(const Tensor &tensor) {
  std::ostringstream oss;
  oss << "Tensor{\n";
  oss << "name: \"" << tensor.name << "\", ";
  oss << "data_type_size: " << tensor.data_type_size << ", ";
  oss << "resource_id: " << tensor.resource_id << ", ";
  oss << "node_type: " << tensor.node_type << ", ";
  oss << "data_type: " << tensor.data_type << ", ";
  oss << "loc: " << HardwareType2Str.at(tensor.loc) << ", ";
  if (!tensor.dim_info.empty()) {
    oss << "dim_info: {";
    for (const auto &sub_axis : tensor.dim_info) {
      oss << sub_axis->name << ", ";
    }
    oss << "}, ";
  }
  oss << "ori_dim_info: {";
  for (const auto &sub_axis : tensor.ori_dim_info) {
    oss << sub_axis->name << ", ";
  }
  oss << "}, ";
  oss << tensor.GetStride();
  oss << tensor.GetRepeat();
  oss << "}";
  return oss.str();
}

std::string AscendGraphParser::TuningSpacePrint(const SubAxis &sub_axis) {
  std::ostringstream oss;
  oss << "SubAxis{\n";
  oss << "name: \"" << sub_axis.name << "\", ";
  oss << "axis_type: " << AxisType2Str.at(sub_axis.axis_type) << ", ";
  oss << "is_bind_multi_core: " << std::boolalpha << sub_axis.is_bind_multi_core << ", ";
  oss << "enable_tail: " << std::boolalpha << sub_axis.enable_tail << ", ";
  oss << "enable_pad: " << std::boolalpha << sub_axis.enable_pad << ", ";
  oss << "is_split: " << std::boolalpha << sub_axis.is_split << ", ";
  oss << "is_node_innerest_dim: " << std::boolalpha << sub_axis.is_node_innerest_dim << ", ";
  oss << "is_last: " << std::boolalpha << sub_axis.is_last << ", ";
  oss << "align: " << sub_axis.align << ", ";
  oss << "repeat: " << ((IsValid(sub_axis.repeat)) ? Str(sub_axis.repeat) : "") << ",";
  oss << ", orig_axis_name: ";
  for (auto &name : sub_axis.orig_axis_name) {
    oss << name << ",";
  }
  oss << ", parent_axis_name: ";
  for (auto &axis : sub_axis.parent_axis) {
    oss << axis->name << ",";
  }
  oss << "}";
  return oss.str();
}

std::string AscendGraphParser::TuningSpacePrint(const Container &container) {
  std::ostringstream oss;
  oss << "Container{\n";
  oss << "name: \"" << container.name << "\", ";
  oss << "buffer_num: \"" << container.GetBufferNum() << "\", ";
  oss << "container_id: " << container.container_id << ", ";
  if (!container.allocated_tensors.empty()) {
    oss << "allocated_tensors: {";
    for (const auto &tensor : container.allocated_tensors) {
      oss << TuningSpacePrint(*tensor) << ", ";
    }
    oss << "}, ";
  }
  if (!container.buf_location.empty()) {
    oss << "buf_location: {";
    for (const auto &buf_scope : container.buf_location) {
      oss << "{" << HardwareType2Str.at(buf_scope) << "}, ";
    }
    oss << "}, ";
  }
  if (!container.coexist_tensors.empty()) {
    oss << "coexist_tensors: {";
    for (const auto &tensors : container.coexist_tensors) {
      oss << "{";
      for (const auto &tensor : tensors) {
        oss << TuningSpacePrint(*tensor) << ", ";
      }
      oss << "}, ";
    }
    oss << "}, ";
  }
  oss << "}";
  return oss.str();
}

std::string AscendGraphParser::TuningSpacePrint() {
  std::ostringstream oss;
  oss << "TuningSpace{ \n";
  oss << "sub_axes: {\n";
  for (const auto &sub_axis : tuning_space_->sub_axes) {
    oss << TuningSpacePrint(*sub_axis) << ", \n";
  }
  oss << "}, \n\n";

  oss << "containers: {\n";
  for (const auto &container : tuning_space_->containers) {
    oss << TuningSpacePrint(*container) << "\n";
  }
  oss << "}, \n\n";

  oss << "node_infos: {\n";
  for (const auto &node_info : tuning_space_->node_infos) {
    oss << TuningSpacePrint(node_info) << "\n";
  }
  oss << "}, \n\n";

  oss << "tensors: {\n";
  for (const auto &node_info : tuning_space_->node_infos) {
    for (auto &ascir_tensor_info : node_info.inputs) {
      oss << TuningSpacePrint(*ascir_tensor_info) << "\n";
    }
    for (auto &ascir_tensor_info : node_info.outputs) {
      oss << TuningSpacePrint(*ascir_tensor_info) << "\n";
    }
  }
  oss << "}, \n\n";

  oss << "block_dim: {\n";
  for (const auto &dim_group : tuning_space_->block_dims) {
    oss << "group: ";
    for (const auto &dim : dim_group) {
      oss << dim->name << ",";
    }
    oss << ";\n";
  }
  oss << "}, \n\n";

  oss << "related_scopes: {\n";
  for (const auto &iter : tuning_space_->related_scopes) {
    oss << iter.first->name << ":";
    for (auto &type : iter.second) {
      oss << HardwareType2Str.at(type) << ",";
    }
    oss << "\n";
  }
  oss << "}, \n";

  oss << "}";
  return oss.str();
}
}  // namespace att

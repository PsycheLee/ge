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
#include "att_const_values.h"
#include "util/thread_local_context.h"
#include "ascend_ir.h"
#include "log.h"

namespace att {
const std::string kInputNamePrefix = "_input_";
const std::string kOutputNamePrefix = "_output_";
const uint32_t kDefaultAlign = 8U;

AxisPosition ConvertAxisType(const ge::Axis::Type &type) {
  static const std::map<ge::Axis::Type, AxisPosition> axis_type_map = {
    {ge::Axis::AXIS_TYPE_ORIGINAL, AxisPosition::ORIGIN},
    {ge::Axis::AXIS_TYPE_BLOCK_OUTER, AxisPosition::OUTER},
    {ge::Axis::AXIS_TYPE_BLOCK_INNER, AxisPosition::INNER},
    {ge::Axis::AXIS_TYPE_TILE_OUTER, AxisPosition::OUTER},
    {ge::Axis::AXIS_TYPE_TILE_INNER, AxisPosition::INNER},
    {ge::Axis::AXIS_TYPE_MERGED, AxisPosition::MERGED},
  };
  if (axis_type_map.find(type) == axis_type_map.end()) {
    ATTLOGE(FAILED, "Convert ascir axis type[%d] failed.", type);
    return AxisPosition::POSERR;
  }
  return axis_type_map.at(type);
}

static std::string DtypeToStr(ge::DataType dtype) {
  static const std::map<ge::DataType, std::string> type_name = {
    {ge::DT_FLOAT, "float32"},
    {ge::DT_FLOAT16, "float16"},
    {ge::DT_UINT8, "uint8"},
  };
  if (type_name.find(dtype) == type_name.end()) {
    return "unknown";
  }
  return type_name.at(dtype);
}

// 获取所有轴对应的原始轴id
Status AscendGraphParser::ParserOriginAxis(const ge::AscGraph &graph) {
  std::queue<int64_t> axis_ids;
  int64_t cur_axis_id;

  for (auto &axis_info : graph.GetAllAxis()) {
    // 稀疏场景记录原始值和向量轴对应关系初始化
    ATT_CHECK_NOTNULL(axis_info, "Get sub axes failed.");
    if (axis_info->type == ge::Axis::AXIS_TYPE_ORIGINAL) {
      orig_to_first_vec_id_.emplace(axis_info->id, axis_info->id);
    }

    axis_ids.push(axis_info->id);
    while (axis_ids.size() > 0U) {
      cur_axis_id = axis_ids.front();
      axis_ids.pop();
      if (orig_axes_info_.find(cur_axis_id) != orig_axes_info_.end()) { // 已经搜索过的直接拿过来用
        orig_axes_info_[axis_info->id].insert(orig_axes_info_[axis_info->id].end(),
                                             orig_axes_info_[cur_axis_id].begin(),
                                             orig_axes_info_[cur_axis_id].end());
        continue;
      }
      ATT_CHK_STATUS_RET(CheckAxisIdValid(cur_axis_id), "Invaild axis id [%ld]", cur_axis_id);
      if (axes_info_[cur_axis_id]->type == ge::Axis::AXIS_TYPE_ORIGINAL) {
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
  if (axes_info_.find(axis_id) == axes_info_.end()) {
    ATTLOGE(FAILED, "Invalid axid id [%ld].", axis_id);
    return FAILED;
  }
  return SUCCESS;
}

Status AscendGraphParser::CheckAxisIdValid(std::vector<int64_t> &axis_ids) {
  for (auto &axis_id : axis_ids) {
    if (axes_info_.find(axis_id) == axes_info_.end()) {
      ATTLOGE(FAILED, "Invalid axid id [%ld].", axis_id);
      return FAILED;
    }
  }
  return SUCCESS;
}

Status AscendGraphParser::ParserSchedInfo(const ge::AscGraph &graph) {
  for (auto &ax : graph.GetAllAxis()) {
    ATT_CHECK_NOTNULL(ax, "Get sub axes failed.");
    axes_info_[ax->id] = ax; // 记录ascend ir轴信息便于后续搜索
  }

  // 获取node调度信息
  for (const auto &node : graph.GetAllNodes()) {
    ATT_CHECK_NOTNULL(node, "Get graph node failed.");
    vector<ge::AxisPtr> axes;  // 记录调度轴
    vector<int64_t> block_dim; // block outer的轴id
    vector<int64_t> valid_axis_ids;
    bool loop_inside_flag = false;
    for (auto &axis_id : node->attr.sched.axis) {
      ATT_CHK_STATUS_RET(CheckAxisIdValid(axis_id), "Invaild axis id [%ld]", axis_id);
      if (axes_info_[axis_id]->type == ge::Axis::AXIS_TYPE_BLOCK_OUTER) {
        block_dim.emplace_back(axis_id);
        continue;
      }
      if (!loop_inside_flag) {
        axes.emplace_back(axes_info_[axis_id]);
      } else {
        valid_axis_ids.emplace_back(axis_id);
      }
      // 遍历到loop_axis停止
      if (axis_id == node->attr.sched.loop_axis) {
        loop_inside_flag = true;
      }
    }
    auto exe_order = node->attr.sched.exec_order;
    exc_order_node_[exe_order] = node;

    struct ScheduleAttr sched_info = {
      axes,
      block_dim,
      exe_order,
      node->attr.sched.loop_axis,
      valid_axis_ids,
    };
    graph_sched_info_.emplace(node, std::move(sched_info));
  }
  return SUCCESS;
}

inline void VisitChildNodes(const std::map<SubAxisPtr, std::vector<SubAxisPtr>> &graph,
                            std::stack<SubAxisPtr> &s,
                            std::map<SubAxisPtr, bool> &visited,
                            std::vector<SubAxisPtr> &result) {
  SubAxisPtr node = s.top();
  bool is_leaf = true;
  if (graph.find(node) == graph.end()) {
    s.pop();
    result.emplace_back(node);
    return;
  }
  auto &childs = graph.at(node);
  for (uint32_t i = 0u; i < childs.size(); i++) {
    if (!visited[childs[i]]) {
      s.push(childs[i]);
      visited[childs[i]] = true;
      is_leaf = false;
    }
  }
  if (is_leaf) {
    s.pop();
    result.emplace_back(node);
  }
}

std::vector<SubAxisPtr> GetVisitOrderGraph(const std::map<SubAxisPtr, std::vector<SubAxisPtr>> &graph) {
  std::map<SubAxisPtr, bool> visited;
  for (auto iter = graph.begin(); iter != graph.end(); iter++) {
    visited[iter->first] == false;
    for (uint32_t i = 0u; i < iter->second.size(); i++) {
      visited[iter->second[i]] = false;
    }
  }
  std::stack<SubAxisPtr> s;
  std::vector<SubAxisPtr> result;
  for (auto iter = graph.begin(); iter != graph.end(); iter++) {
    if (!visited[iter->first]) {
      s.push(iter->first);
      visited[iter->first] = true;
      while (!s.empty()) {
        VisitChildNodes(graph, s, visited, result);
      }
    }
  }
  return result;
}

Status AscendGraphParser::ModifySubAxisSize() {
  std::map<SubAxisPtr, std::vector<SubAxisPtr>> parent_to_childs;
  for (auto &sub_axis : sub_axes_info_) {
    for (auto &parent : sub_axis.second->parent_axis) {
      parent_to_childs[parent].emplace_back(sub_axis.second);
    }
  }
  // 叶子节点到根节点的顺序
  auto axis_orders = GetVisitOrderGraph(parent_to_childs);
  // 逆序遍历
  for (auto iter = axis_orders.rbegin(); iter != axis_orders.rend(); iter++) {
    if ((*iter)->parent_axis.empty()) {
      continue;
    }
    SizeInfo axis_size = (*iter)->repeat;
    Expr target_expr = IntImm(1);
    for (auto &parent_sub_axis : (*iter)->parent_axis) {
      ATTLOGD("Get axis [%s] parent axis [%s].", (*iter)->name.c_str(), parent_sub_axis->name.c_str());
      if (axis_size.IsContain(parent_sub_axis->repeat)) {
        target_expr = Mul(target_expr, parent_sub_axis->repeat.GetSize());
        axis_size = axis_size.Subs(parent_sub_axis->repeat);
      }
    }
    ATTLOGD("Get axis [%s] parent size [%s].", (*iter)->name.c_str(), target_expr->Str().c_str());
    if (target_expr->Eq(IntImm(1))) {
      continue;
    }
    target_expr = Ceiling(Mul(target_expr, axis_size.GetSize()));
    (*iter)->repeat.size_expr_ = target_expr;
  }
  return SUCCESS;
}

Status AscendGraphParser::CreateSubAxisInfo(const ge::AscGraph &graph) {
  std::vector<std::string> orig_name;
  for (auto &axis_info : graph.GetAllAxis()) {
    ATT_CHECK_NOTNULL(axis_info, "Get sub axes failed.");
    if (sub_axes_info_.find(axis_info->id) == sub_axes_info_.end()) {
      SubAxisPtr sub_axis_ptr = MakeShared<SubAxis>();
      ATT_CHECK_NOTNULL(sub_axis_ptr, "Create sub axes failed.");
      ParserSubAxis(axis_info, graph, sub_axis_ptr);
      if (orig_axes_info_.find(axis_info->id) != orig_axes_info_.end()) {
        for (auto &axis_id : orig_axes_info_[axis_info->id]) {
          if (axes_info_.find(axis_id) != axes_info_.end()) {
            orig_name.emplace_back(axes_info_[axis_id]->name);
          }
        }
      }
      sub_axis_ptr->orig_axis_name = orig_name;
      sub_axes_info_[axis_info->id] = sub_axis_ptr;
      orig_name.clear();
    }
  }
  for (auto &ax : graph.GetAllAxis()) {
    ATT_CHECK_NOTNULL(ax, "Get sub axes failed.");
    for (size_t i = 0U; i < ax->from.size(); i++) {
      parent_axes_info_[ax->id].push_back(ax->from[i]);
    }
  }
  //  BindMulticore属性传递到原始轴
  int64_t origin_axis;
  for (auto &axis_info : graph.GetAllAxis()) {
    ATT_CHECK_NOTNULL(axis_info, "Get sub axes failed.");
    if (sub_axes_info_[axis_info->id]->is_bind_multi_core) {
      for (auto &origin_axis : orig_axes_info_[axis_info->id]) {
        sub_axes_info_[origin_axis]->is_bind_multi_core = true;
      }
    }
  }
  MakeSubAxisRelation();
  ModifySubAxisSize();
  return SUCCESS;
}

void AscendGraphParser::ParserSubAxis(const ge::AxisPtr &axis, const ge::AscGraph &graph, SubAxisPtr &sub_axis_ptr) {
  auto name = axis->name;
  // 轴没有设置名字用轴id表示，轴id唯一
  if (name.empty()) {
    name += std::to_string(axis->id);
  }
  sub_axis_ptr->name = name;

  if ((axis->type == ge::Axis::AXIS_TYPE_BLOCK_INNER) || (axis->type == ge::Axis::AXIS_TYPE_BLOCK_OUTER)) {
    sub_axis_ptr->is_bind_multi_core = true;
  } else {
    sub_axis_ptr->is_bind_multi_core = false;
  }
  sub_axis_ptr->enable_pad = axis->allow_oversize_axis;
  sub_axis_ptr->enable_tail = axis->allow_unaligned_tail;
  sub_axis_ptr->axis_type = ConvertAxisType(axis->type);
  sub_axis_ptr->is_split = (sub_axis_ptr->axis_type == AxisPosition::OUTER);
  sub_axis_ptr->align = axis->align;

  if (!axis->size.nums.empty() && (graph.GetAllSizeVar()[axis->size.nums[0]]->type == ge::SizeVar::SIZE_TYPE_CONST)) {
    sub_axis_ptr->value = graph.GetAllSizeVar()[axis->size.nums[0]]->value;
  } else {
    sub_axis_ptr->value = kVarValue;
  }

  for (auto &num : axis->size.nums) {
    sub_axis_ptr->repeat.nums.emplace_back(graph.GetAllSizeVar()[num]->name);
  }
  for (auto &den : axis->size.dens) {
    sub_axis_ptr->repeat.dens.emplace_back(graph.GetAllSizeVar()[den]->name);
  }
  sub_axis_ptr->repeat.value_range = axis->size.value_range;
}

void AscendGraphParser::MakeSubAxisRelation(void) {
  for (auto &sub : sub_axes_info_) {
    if (orig_axes_info_.find(sub.first) != orig_axes_info_.end()) {
      for (auto &axis_id : orig_axes_info_[sub.first]) {
        if (sub_axes_info_.find(axis_id) != sub_axes_info_.end()) {
          sub.second->orig_axis.emplace_back(sub_axes_info_[axis_id]);
        }
      }
      for (auto &axis_id : parent_axes_info_[sub.first]) {
        if (sub_axes_info_.find(axis_id) != sub_axes_info_.end()) {
          sub.second->parent_axis.emplace_back(sub_axes_info_[axis_id]);
        }
      }
    }
  }
}

SizeInfo AscendGraphParser::ConvertAscirSize(const ge::SizeExpr &tensor_size, const ge::AscGraph &graph) {
  SizeInfo size_info;
  if (tensor_size == 1) {
    size_info.value = 1;
    return size_info;
  }
  if (tensor_size == 0) {
    size_info.value = 0;
    size_info.is_zero = true;
    return size_info;
  }
  for (auto &num : tensor_size.nums) {
    size_info.nums.emplace_back(graph.GetAllSizeVar()[num]->name);
  }
  for (auto &den : tensor_size.dens) {
    size_info.dens.emplace_back(graph.GetAllSizeVar()[den]->name);
  }
  return size_info;
}

Status AscendGraphParser::ParseTensorMemInfo(const ge::AscTensorAttr &ascir_tensor_info,
                                             const TensorPtr &tensor) {
  ContainerPtr container;
  if (ascir_tensor_info.mem.alloc_type == ge::AllocType::ALLOC_TYPE_QUEUE) {
    if (queue_containers_.find(ascir_tensor_info.que.id) == queue_containers_.end()) {
      const std::string user_set_name = ascir_tensor_info.que.name;
      std::string name = user_set_name.empty() ? "Q" + std::to_string(ascir_tensor_info.que.id) :
        user_set_name;
      auto queue_ptr = MakeShared<Queue>(name);
      ATT_CHECK_NOTNULL(queue_ptr, "Create queue failed.");
      queue_ptr->container_id = ascir_tensor_info.que.id;
      queue_ptr->buffer_num = ascir_tensor_info.que.buf_num;

      if (ascir_tensor_info.mem.hardware == ge::MemHardware::MEM_HARDWARE_GM) {
        queue_ptr->buf_location.emplace_back(HardwareDef::GM);
      } else {
        queue_ptr->buf_location.emplace_back(HardwareDef::UB);
      }
      queue_containers_[ascir_tensor_info.que.id] = queue_ptr;
    }
    container = queue_containers_[ascir_tensor_info.que.id];
    container->allocated_tensors.emplace_back(tensor);
    auto tqueue = static_cast<Queue*>(container.get());
    tqueue->buffer_num = (tqueue->buffer_num > ascir_tensor_info.que.buf_num) ? tqueue->buffer_num :
                         ascir_tensor_info.que.buf_num;
  } else if (ascir_tensor_info.mem.alloc_type == ge::AllocType::ALLOC_TYPE_BUFFER) {
    if (buf_containers_.find(ascir_tensor_info.buf.id) == buf_containers_.end()) {
      const std::string user_set_name = ascir_tensor_info.buf.name;
      std::string name = user_set_name.empty() ? "BUF" + std::to_string(ascir_tensor_info.buf.id) :
        user_set_name;
      auto buf_ptr = MakeShared<Buf>(name);
      ATT_CHECK_NOTNULL(buf_ptr, "Create buffer failed.");
      buf_ptr->container_id = ascir_tensor_info.buf.id;
      if (ascir_tensor_info.mem.hardware == ge::MemHardware::MEM_HARDWARE_GM) {
        buf_ptr->buf_location.emplace_back(HardwareDef::GM);
      } else {
        buf_ptr->buf_location.emplace_back(HardwareDef::UB);
      }
      buf_containers_[ascir_tensor_info.buf.id] = buf_ptr;
    }
    container = buf_containers_[ascir_tensor_info.buf.id];
    container->allocated_tensors.emplace_back(tensor);

  } else {
    ATTLOGW("Mem alloc type[%d].", static_cast<int32_t>(ascir_tensor_info.mem.alloc_type));
  }
  if (container != nullptr) {
    for (const auto &axis_id : ascir_tensor_info.vectorized_axis) {
      for (const auto &buf_scope : container->buf_location) {
        tuning_space_->related_scopes[sub_axes_info_[axis_id]].insert(buf_scope);
      }
    }
  }

  if ((container != nullptr) && (ascir_tensor_info.opt.merge_scope != ge::kIdNone)) {
    combined_tensors_[container][ascir_tensor_info.opt.merge_scope].emplace_back(tensor);
  }
  if (container == nullptr) {
    ATTLOGW("Tensor [%s] container not get.", tensor->name.c_str());
  } else {
    ATTLOGD("Get tensor [%s] container [%s][%d] success.", tensor->name.c_str(),
      container->name.c_str(), container->container_id);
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

void AscendGraphParser::SetContinuesStrides(TensorPtr &tensor, ge::AscTensorAttr &tensor_attr, const ge::AscGraph &graph) {
  ATTLOGD("tensor [%s] repeat size : %d", tensor->name.c_str(), tensor->repeat.size());
  if (!tensor_attr.vectorized_strides.empty()) {
    tensor->stride.clear();
    for (auto &stride : tensor_attr.vectorized_strides) {
      tensor->stride.emplace_back(ConvertAscirSize(stride, graph));
    }
  } else {  // 当tensor没有设置vectorized_strides时，根据repeat计算stride
    std::vector<SizeInfo> new_stride;
    if (tensor->repeat.size() < 2U) {
      return;
    }
    new_stride.resize(tensor->stride.size());
    bool set_innerest_strde{false};
    int32_t pre_no_zero_index;  // 记录上一个非0 stride的子轴
    for (int32_t i = (static_cast<int32_t>(tensor->repeat.size()) - 1); i >= 0; --i) {
      // stride为0的维度， stride不修改
      if (tensor->stride[i].GetSize()->Eq(IntImm(0))) {
        new_stride[i] = tensor->stride[i];
        continue;
      }
      // 从内到外遇到第一个stride非0的子轴，其stride设置为1
      if (!set_innerest_strde) {
        SizeInfo last_dim_size;
        last_dim_size.value = 1;
        new_stride[i] = last_dim_size;
        set_innerest_strde = true;
        pre_no_zero_index = i;
        continue;
      }
      SizeInfo stride_size;
      stride_size.size_expr_ = Mul(tensor->repeat[pre_no_zero_index].GetSize(), tensor->stride[pre_no_zero_index].GetSize());
      new_stride[i] = stride_size;
      pre_no_zero_index = i;
    }
    tensor->stride = new_stride;
  }
  return;
}

Status AscendGraphParser::ParseTensorDims(TensorPtr &tensor, ge::AscTensorAttr &tensor_attr,
                                           const ge::AscGraph &graph,
                                           const std::vector<int64_t> &loop_inside_axis_ids) {
  std::unordered_map<int64_t, int64_t> rec_idx;
  std::set<int64_t> valid_axis_ids_set(loop_inside_axis_ids.begin(), loop_inside_axis_ids.end());
  std::unordered_map<int64_t, int64_t> axis_id_to_index;
  for (size_t i = 0u; i < tensor_attr.axis.size(); i++) {
    axis_id_to_index[tensor_attr.axis[i]] = i;
  }
  for (auto &axis_id : tensor_attr.vectorized_axis) {
    // vectorized轴必须要在tensor轴中，不在需要报错。
    if (axis_id_to_index.find(axis_id) == axis_id_to_index.end()) {
      ATTLOGE(FAILED, "Vectorized axis[%ld] not in tensor axis.", axis_id);
      return FAILED;
    }
    auto axis_index = axis_id_to_index[axis_id];
    auto axis_repeat = ConvertAscirSize(tensor_attr.repeats[axis_index], graph);
    auto axis_stride = ConvertAscirSize(tensor_attr.strides[axis_index], graph);
    // repeat == 1 && stride ==0 表示是一个无效轴， 需要跳过
    if ((axis_repeat.GetSize()->Eq(IntImm(1))) && (axis_stride.GetSize()->Eq(IntImm(0)))) {
      continue;
    }
    tensor->repeat.emplace_back(axis_repeat);
    tensor->stride.emplace_back(axis_stride);
    tensor->dim_info.emplace_back(sub_axes_info_[axis_id]);
    if (valid_axis_ids_set.count(axis_id) != 0u) {
      tensor->loop_info.emplace_back(true);
    } else {
      tensor->loop_info.emplace_back(false);
    }
    // 给L2建模后续拆分出去用一个函数表达
    for (int64_t j = 0; j < axis_index; j++) {
      if ((rec_idx.find(j) != rec_idx.end()) && (orig_axes_info_[axis_id] == orig_axes_info_[rec_idx[j]])) {
        tensor->orig_idx.emplace_back(j);
        break;
      }
    }
    if (tensor->orig_idx.size() < tensor->repeat.size()) {
      tensor->orig_idx.emplace_back(axis_index);
    }
    rec_idx[axis_index] = axis_id;
  }
  // 处理tensor的strides
  SetContinuesStrides(tensor, tensor_attr, graph);
  if (tensor->stride.size() != tensor->dim_info.size()) {
    ATTLOGE(FAILED, "Tenosr [%s] stride num[%lu] not equal to dim info num[%lu].",
            tensor->name.c_str(), tensor->stride.size(), tensor->dim_info.size());
    return FAILED;
  }
  return SUCCESS;
}

Status AscendGraphParser::GetTensorAxes(TensorPtr &tensor, ge::AscTensorAttr &tensor_attr, const ge::AscGraph &graph,
                                         int64_t &loop_axis, const std::vector<int64_t> &loop_inside_axis_ids) {
  // 目前tensor axis等同node的axis
  auto axis_num = tensor_attr.axis.size();
  // 获取vectorized轴之外包含stride==0的repeat信息
  if (tensor_attr.vectorized_axis.size() == 0U) {
    ATTLOGW("Get tensor [%s] vectorized axis num==0.",  tensor->name.c_str());
    return SUCCESS;
  }
  // 下面的循环体用于L2建模，建议用函数封装
  bool enter_block = false;
  for (size_t i = 0U; i < axis_num; i++) {
    if (find(tensor_attr.vectorized_axis.begin(), tensor_attr.vectorized_axis.end(), tensor_attr.axis[i]) ==
             tensor_attr.vectorized_axis.end()) {
      if (sub_axes_info_[tensor_attr.axis[i]]->is_bind_multi_core) {
        enter_block = true;
      }
      if (!enter_block) {
        continue;
      }
      // 非向量轴且是block inner轴
      tensor->ori_dim_info.emplace_back(sub_axes_info_[tensor_attr.axis[i]]);
      tensor->ori_repeat.emplace_back(ConvertAscirSize(tensor_attr.repeats[i], graph));
      if (tensor_attr.strides[i].is_zero) {
        SizeInfo size_info;
        size_info.is_zero = true;
        tensor->ori_stride.emplace_back(size_info);
      } else {
        tensor->ori_stride.emplace_back(ConvertAscirSize(tensor_attr.strides[i], graph));
      }
      if (tensor_attr.axis[i] == loop_axis) {
        break;
      }
    }
  }
  auto res = ParseTensorDims(tensor, tensor_attr, graph, loop_inside_axis_ids);
  ATT_CHK_STATUS_RET(res, "Parse tensor dims failed.");
  ParseTensorOrigIdx(tensor);
  return SUCCESS;
}

Status AscendGraphParser::GetTensorAttrs(const ge::AscNodePtr &node, const TensorPtr &tensor, size_t id, bool input) {
  if (input) {
    if (id >= node->inputs.Size()) {
      ATTLOGE(FAILED, "Get tensor [%zu] info failed.", id);
      return PARAM_INVALID;
    }
    auto &ascir_tensor_info = node->inputs[id];
    ATT_CHK_STATUS_RET(ParseTensorMemInfo(ascir_tensor_info, tensor), "Parse tensor info failed.");
  } else {
    if (id >= node->outputs().size()) {
      ATTLOGE(FAILED, "Get tensor [%zu] info failed.", id);
      return PARAM_INVALID;
    }
    auto &ascir_tensor_info = node->outputs[id];
    ATT_CHK_STATUS_RET(ParseTensorMemInfo(ascir_tensor_info, tensor), "Parse tensor info failed.");
  }
  return SUCCESS;
}

Status AscendGraphParser::SetAxisPriority(const ge::AscGraph &graph) {
  std::vector<SubAxisPtr> dims;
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
    ATT_CHECK_NOTNULL(node, "Get graph node failed.");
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

Status AscendGraphParser::ParserNodeOutputInfos(const ge::AscNodePtr &ge_node, const ge::AscGraph &graph,
                                                int64_t &loop_axis, NodeInfo &node_info,
                                                const std::vector<int64_t> &loop_inside_axes_ids) {
  uint32_t depth = 0U;

  for (size_t out_id = 0U; out_id < ge_node->outputs().size(); out_id++) {
    // 取vectorized axis作为tensor dim, 认为vectorized axis的size才会占用local buffer
    auto &output_tensor = ge_node->outputs[out_id];
    ATT_CHK_STATUS_RET(CheckAxisIdValid(output_tensor.vectorized_axis), "Invaild axis id.");
    ATT_CHK_STATUS_RET(CheckAxisIdValid(output_tensor.axis), "Invaild axis id.");
    // 向量轴为空不需要创建tensor
    if (output_tensor.vectorized_axis.empty()) {
      ATTLOGD("Node [%s] output [%zu] output vectorized size empty.", node_info.name.c_str(), out_id);
      continue;
    }

    TensorPtr tensor = MakeShared<Tensor>();
    ATT_CHECK_NOTNULL(tensor, "Create tensor failed.");
    tensor->name = ge_node->GetName() + kOutputNamePrefix + std::to_string(out_id);
    auto data_type = ge_node->outputs[out_id].dtype;
    ATTLOGD("Get node [%s] output[%zu] output datatype [%s] name[%s]", node_info.name.c_str(), out_id,
             DtypeToStr(data_type).c_str(), tensor->name.c_str());

    tensor->owner_node = ge_node->GetName();
    tensor->data_type = DtypeToStr(data_type);
    tensor->data_type_size = ge::GetSizeByDataType(data_type);
    if (output_tensor.mem.hardware == ge::MemHardware::MEM_HARDWARE_GM) {
      tensor->loc = HardwareDef::GM;
    } else if (output_tensor.mem.hardware == ge::MemHardware::MEM_HARDWARE_UB) {
      tensor->loc = HardwareDef::UB;
    }

    ATT_CHK_STATUS_RET(GetTensorAxes(tensor, output_tensor, graph, loop_axis, loop_inside_axes_ids),
                       "Get tensor size[%s] failed.", tensor->name.c_str());

    ATT_CHK_STATUS_RET(GetTensorAttrs(ge_node, tensor, out_id, false),
                       "Get node[%s] output [%zu] attrs failed.", node_info.name.c_str(), out_id);

    if (output_tensor.mem.alloc_type == ge::AllocType::ALLOC_TYPE_QUEUE) {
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
  auto &input_tensor = ge_node->inputs[in_id];

  if (input_tensor.mem.hardware == ge::MemHardware::MEM_HARDWARE_GM) {
    tensor->loc = HardwareDef::GM;
    if (peer_out != nullptr) {
      if (peer_out->GetOwnerNode()->GetType() == kNodeData) {
        tensor->loc = HardwareDef::GM;
      } else {
        tensor->loc = HardwareDef::L2;
      }
    }
  } else if (input_tensor.mem.hardware == ge::MemHardware::MEM_HARDWARE_UB) {
    tensor->loc = HardwareDef::UB;
  }
  if (ge_node->GetType() == kNodeLoad) {
    if (peer_out != nullptr) {
      if (peer_out->GetOwnerNode()->GetType() == kNodeData) {
        tensor->loc = HardwareDef::GM;
      } else {
        tensor->loc = HardwareDef::L2;
      }
    } else {
      tensor->loc = HardwareDef::GM;
    }
  }
}

Status AscendGraphParser::ParserNodeInputInfos(const ge::AscNodePtr &ge_node, const ge::AscGraph &graph,
                                               int64_t &loop_axis, NodeInfo &node_info,
                                               const std::vector<int64_t> &loop_inside_axes_ids) {
  uint32_t depth = 0U;

  for (size_t in_id = 0U; in_id < ge_node->inputs.Size(); in_id++) {
    auto &input_tensor = ge_node->inputs[in_id];
    ATT_CHK_STATUS_RET(CheckAxisIdValid(input_tensor.vectorized_axis), "Invaild axis id.");
    ATT_CHK_STATUS_RET(CheckAxisIdValid(input_tensor.axis), "Invaild axis id.");
    TensorPtr tensor = MakeShared<Tensor>();
    ATT_CHECK_NOTNULL(tensor, "Create tensor failed.");
    tensor->name = ge_node->GetName() + kInputNamePrefix + std::to_string(in_id);
    auto data_type = ge_node->inputs[in_id].dtype;
    ATTLOGD("Get node [%s] input[%zu] datatype [%s] name[%s]", node_info.name.c_str(), in_id,
            DtypeToStr(data_type).c_str(), tensor->name.c_str());
    // 取vectorized axis作为tensor dim, 认为vectorized axis的size才会占用local buffer
    ATT_CHK_STATUS_RET(GetTensorAxes(tensor, ge_node->inputs[in_id], graph, loop_axis, loop_inside_axes_ids),
                       "Get tensor size[%s] failed.", tensor->name.c_str());

    // 只有data类型的输入 tensor才有mem信息
    auto peer_out = ge_node->GetInDataAnchor(in_id)->GetPeerOutAnchor();
    if (peer_out != nullptr) {
      if (peer_out->GetOwnerNode()->GetType() == kNodeData) {
        ATT_CHK_STATUS_RET(GetTensorAttrs(ge_node, tensor, in_id, true),
                           "Get node[%s] input [%zu] attrs failed.", node_info.name.c_str(), in_id);
      }
      tensor->node_type = peer_out->GetOwnerNode()->GetType();
    }
    tensor->owner_node = ge_node->GetName();
    tensor->data_type = DtypeToStr(data_type);

    UpdateTensorLocType(ge_node, in_id, tensor);

    tensor->data_type_size = ge::GetSizeByDataType(data_type);
    if (input_tensor.mem.alloc_type == ge::AllocType::ALLOC_TYPE_QUEUE) {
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
  NodeInfo node_info;
  node_info.name = ge_node->GetName();
  node_info.node_type = ge_node->GetType();
  node_info.trans_config = "";

  int64_t loop_axis = attrs.loop_axis_id;
  auto loop_inside_axes_ids = attrs.valid_axes_ids;

  ATT_CHK_STATUS_RET(ParserNodeOutputInfos(ge_node, graph, loop_axis, node_info, loop_inside_axes_ids),
                     "Parser node output info failed.");
  ATT_CHK_STATUS_RET(ParserNodeInputInfos(ge_node, graph, loop_axis, node_info, loop_inside_axes_ids),
                     "Parser node input info failed.");

  for (const auto &axis_info : attrs.sched_axis_info) {
    if (sub_axes_info_.find(axis_info->id) != sub_axes_info_.end()) {
      node_info.loop_axes.emplace_back(sub_axes_info_[axis_info->id]);
    }
  }
  for (const auto &axis_info : attrs.valid_axes_ids) {
    if (sub_axes_info_.find(axis_info)!= sub_axes_info_.end()) {
      node_info.in_loop_axes.emplace_back(sub_axes_info_[axis_info]);
    }
  }
  tuning_space_->node_infos.emplace_back(node_info);
  return SUCCESS;
}

void AscendGraphParser::AssembleTensorInfos() {
  ATTLOGD("Assemble tensor info start.");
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
  ATTLOGD("Assemble tensor info success.");
}

Status AscendGraphParser::ParserBlockDimInfo(const ge::AscGraph &graph) {
  std::vector<std::vector<int64_t>> visited;
  std::vector<int64_t> block_info;

  for (auto &node_order : exc_order_node_) {
    auto &node = node_order.second;
    if (graph_sched_info_.find(node) == graph_sched_info_.end()) {
      continue;
    }
    block_info = graph_sched_info_[node].block_out_dim_info;
    if(block_info.size() == 0U) {
      continue;
    }
    std::sort(block_info.begin(), block_info.end());
    if (find(visited.begin(), visited.end(), block_info) != visited.end()) {
      continue;
    }
    visited.emplace_back(block_info);
  }
  for (auto &block_ids : visited) {
    std::vector<SubAxisPtr> sub_axes;
    for (auto &block_id : block_ids) {
      ATT_CHECK_NOTNULL(sub_axes_info_[block_id], "Get sub axis info failed.");
      sub_axes.emplace_back(sub_axes_info_[block_id]);
    }
    tuning_space_->block_dims.emplace_back(sub_axes);
  }
  return SUCCESS;
}

void AscendGraphParser::ParserOptionalInfos(const ge::AscGraph &graph) {
  auto optional_infos = graph.GetAllOptional();
  for (auto optional_info : optional_infos) {
    if (optional_info == nullptr) {
      continue;
    }
    Optional optional;
    optional.optional_name = optional_info->name;
    optional.data_type = optional_info->data_type;
    optional.min_value = optional_info->min_value;
    optional.max_value = optional_info->max_value;
    ATTLOGI("Get optional info: name[%s], idx[%u], data_type[%s], min_value[%s], max_value[%s].",
            optional.optional_name.c_str(), optional_info->idx, optional.data_type.c_str(),
            optional.min_value.c_str(), optional.max_value.c_str());
    tuning_space_->graph_input_infos.optional_atts[optional_info->idx] = optional;
  }
}

Status AscendGraphParser::CheckGraphInputInfos() {
  uint32_t axis_map_num = 0;
  uint32_t origin_var_axis_num = 0;
  for (auto &axis : tuning_space_->sub_axes) {
    if ((axis->axis_type == AxisPosition::ORIGIN) && (axis->value == kVarValue)) {
      origin_var_axis_num++;
      if (axis->axis_continuous_map.size() != 0U) {
        axis_map_num++;
      } else {
        ATTLOGI("Axis [%s] not set input map info.", axis->name.c_str());
      }
    }
  }
  if ((axis_map_num != 0U) && (axis_map_num != origin_var_axis_num)) {
    ATTLOGE(FAILED, "Some axis not set input map info.");
    return FAILED;
  }
  return SUCCESS;
}

void AscendGraphParser::ParserInputNodeAttr(const std::shared_ptr<ge::AscNode> &node, int32_t &index,
                                            std::vector<std::vector<int64_t>> &axis_continuous_map,
                                            int32_t &format) {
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
  ATTLOGI("Input node [%s] index [%d], format [%d].", node->GetName().c_str(), index, format);
}

Status AscendGraphParser::ParserGraphInputInfos(const ge::AscGraph &graph) {
  for (const auto &node : graph.GetInputNodes()) {
    ATT_CHECK_NOTNULL(node, "Get graph node failed.");
    if (node->outputs().size() != 1U) {
      ATTLOGE(FAILED, "Input node [%s] output only one.", node->GetName().c_str());
      return FAILED;
    }
    int32_t index = -1;
    std::vector<std::vector<int64_t>> axis_continuous_map;
    int32_t format = -1;
    ParserInputNodeAttr(node, index, axis_continuous_map, format);

    auto &output_tensor = node->outputs[0U];
    if (index == kInvalidIndex) {
      continue;
    }
    auto &input_atts = tuning_space_->graph_input_infos.input_atts;
    if (input_atts.find(index) != input_atts.end()) {
      ATTLOGE(FAILED, "Input node [%s] have same index [%d].", node->GetName().c_str(), index);
      return FAILED;
    }
    auto sched_axis = (node->attr.sched.initial_axis.size()) == 0 ? node->attr.sched.axis :
                      node->attr.sched.initial_axis;
    if (sched_axis.size() != axis_continuous_map.size()) {
      ATTLOGE(FAILED, "Input node [%s] axis size not same continuous map size.", node->GetName().c_str());
      return FAILED;
    }
    InputTensor tensor_info;
    tensor_info.data_type = static_cast<int32_t>(output_tensor.dtype);
    tensor_info.format = format;
    input_atts[static_cast<uint32_t>(index)] = tensor_info;
    for (auto idx = 0U; idx < sched_axis.size(); idx++) {
      auto axis_id = sched_axis[idx];
      ATT_CHK_STATUS_RET(CheckAxisIdValid(axis_id), "Invaild axis id [%ld]", axis_id);
      if (sub_axes_info_[axis_id]->axis_type != AxisPosition::ORIGIN) {
        ATTLOGE(FAILED, "Input node [%s] axis must is original.", node->GetName().c_str());
        return FAILED;
      }
      // 范围值最多不能超过两个
      if (axis_continuous_map[idx].size() > 2U) {
        ATTLOGE(FAILED, "Input node [%s] axis [%s] map setting error.", node->GetName().c_str(),
                sub_axes_info_[axis_id]->name.c_str());
        return FAILED;
      }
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
  for (auto &node_order : exc_order_node_) {
    auto &node = node_order.second;
    auto node_iter = graph_sched_info_.find(node);
    if (node_iter == graph_sched_info_.end()) {
      continue;
    }
    const auto &sched_attrs = node_iter->second;
    ATT_CHK_STATUS_RET(ConvertNodeInfos(node, sched_attrs, graph), "Parse node info failed.");
  }

  for (auto sub_axis : sub_axes_info_) {
    tuning_space_->sub_axes.emplace_back(sub_axis.second);
  }

#ifdef OPEN_SPARSE
  // sparse场景
  GetAxisInfoForSparse();
  ATT_CHK_STATUS_RET(ParserSparseInfos(graph), "Parse sparse info failed.");
#endif

  ATT_CHK_STATUS_RET(ParserBlockDimInfo(graph), "Parse block dim info failed.");
  AssembleTensorInfos();
  SetAxisPriority(graph);
  ParserOptionalInfos(graph);
  ATT_CHK_STATUS_RET(ParserGraphInputInfos(graph), "Parser graph input info failed.");
  ATT_CHK_STATUS_RET(CheckGraphInputInfos(), "Graph input info setting failed.");

  for (const auto &axis_info : sub_axes_info_) {
    ATTLOGI("Axis id[%lu], info [%s]", axis_info.first, axis_info.second->ToString().c_str());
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
  for (auto &node_order : exc_order_node_) {
    auto node = node_order.second;
    if ((node->GetType() == kNodeData) || (node->GetType() == kNodeWorkspace) ||
        (node->GetType() == kNodeTbufData)) {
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
    ATTLOGE(FAILED, "Only support 1 group of sparse axis!");
    return FAILED;
  }
  auto sparse_val = sparse_info[0];
  if (sparse_val.type != ge::Sparse::SPARSE_TYPE_OBLIQUE_BAND) {
    ATTLOGE(FAILED, "Only support SPARSE_TYPE_OBLIQUE_BAND!");
    return FAILED;
  }

  auto pre_axis = sparse_val.value.ob.pre;
  auto next_axis = sparse_val.value.ob.next;
  ATT_CHK_STATUS_RET(CheckAxisIdValid(pre_axis.id), "Invaild axis id [%ld]", pre_axis.id);
  ATT_CHK_STATUS_RET(CheckAxisIdValid(next_axis.id), "Invaild axis id [%ld]", next_axis.id);
  if ((axes_info_[pre_axis.id]->type != ge::Axis::AXIS_TYPE_ORIGINAL) &&
      (axes_info_[next_axis.id]->type != ge::Axis::AXIS_TYPE_ORIGINAL)) {
    ATTLOGE(FAILED, "The sparse axis is not an original axis!");
    return FAILED;
  }
  sub_axes_info_[pre_axis.id]->sparse_group.sparse_type = 1;
  sub_axes_info_[pre_axis.id]->sparse_group.group_id = 0;
  sub_axes_info_[pre_axis.id]->sparse_group.sparse_idx = 0;
  Expr size = ConvertAscirSize(pre_axis.position, graph).GetSize();
  sub_axes_info_[pre_axis.id]->sparse_group.token = (size != nullptr) ? size->Str() : "";
  sub_axes_info_[next_axis.id]->sparse_group.sparse_type = 1;
  sub_axes_info_[next_axis.id]->sparse_group.group_id = 0;
  sub_axes_info_[next_axis.id]->sparse_group.sparse_idx = 1;
  size = ConvertAscirSize(next_axis.position, graph).GetSize();
  sub_axes_info_[next_axis.id]->sparse_group.token = (size != nullptr) ? size->Str() : "";

  for (auto &pair : orig_to_first_vec_id_) {
    Expr repeat = sub_axes_info_[pair.second]->GetRepeat();
    sub_axes_info_[pair.first]->basic = (repeat != nullptr) ? repeat->Str() : "";
  }
  return SUCCESS;
}
#endif

Status AscendGraphParser::GraphParser(const ge::AscGraph &graph) {
  ATT_CHK_STATUS_RET(ParserSchedInfo(graph), "Parser sched info failed.");
  ATT_CHK_STATUS_RET(ParserOriginAxis(graph), "Parser origin axis info failed.");
  ATT_CHK_STATUS_RET(CreateSubAxisInfo(graph), "Create sub axis info failed.");
  ATT_CHK_STATUS_RET(ConvertToTuningSpace(graph),
                     "Construct tuning space from infos failed");
  std::string dump_debug_info;
  if (GetThreadLocalContext().GetOption(kDumpDebugInfo, dump_debug_info) != SUCCESS) {
    return SUCCESS;
  }
  std::ofstream tuning_space_file(dump_debug_info + "tuning_space.json", std::ios::trunc);
  if (tuning_space_file.is_open()) {
    tuning_space_file << TuningSpacePrint();
    tuning_space_file.close();
  }
  return SUCCESS;
}

std::string AscendGraphParser::TuningSpacePrint(const NodeInfo &node_info) {
  std::ostringstream oss;
  Expr size = IntImm(1U);
  for (auto &loop_axis : node_info.loop_axes) {
    size = Mul(size, loop_axis->repeat.GetSize());
  } 
  std::string loop_times = (size != nullptr) ? size->Str() : "";
  oss << "NodeInfo{\n";
  oss << "name: \"" << node_info.name << "\", ";
  oss << "node_type: \"" << node_info.node_type << "\", ";
  oss << "trans_config: \"" << node_info.trans_config << "\", ";
  oss << "loop_times: " << loop_times << ", ";
  oss << "depth: " << node_info.depth << ", ";
  if (!node_info.inputs.empty()) {
    oss << "inputs: {";
    for (const auto& tensor : node_info.inputs) {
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
  oss << "value: " << sub_axis.value << ", ";
  oss << "align: " << sub_axis.align << ", ";
  oss << "repeat: " << ((sub_axis.GetRepeat() != nullptr) ? sub_axis.GetRepeat()->Str() : "") << ",";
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
}

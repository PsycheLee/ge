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
#include <queue>
#include "ascir.h"
#include "ascir_utils.h"
#include "log.h"

namespace att {

const std::string kInputNamePrefix = "_input_";
const std::string kOutputNamePrefix = "_output_";

AxisPosition ConvertAxisType(const ascir::Axis::Type &type) {
  static const std::map<ascir::Axis::Type, AxisPosition> axis_type_map = {
    {ascir::Axis::AXIS_TYPE_ORIGINAL, AxisPosition::ORIGIN},
    {ascir::Axis::AXIS_TYPE_BLOCK_OUTER, AxisPosition::OUTER},
    {ascir::Axis::AXIS_TYPE_BLOCK_INNER, AxisPosition::INNER},
    {ascir::Axis::AXIS_TYPE_TILE_OUTER, AxisPosition::OUTER},
    {ascir::Axis::AXIS_TYPE_TILE_INNER, AxisPosition::INNER},
    {ascir::Axis::AXIS_TYPE_MERGED, AxisPosition::MERGED},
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
void AscendGraphParser::ParserOriginAxis(const ascir::Graph &graph) {
  std::queue<int64_t> axis_ids;
  int64_t cur_axis_id;

  for (auto &axis_info : graph.axis()) {
    // 稀疏场景记录原始值和向量轴对应关系初始化
    if (axis_info.type == ascir::Axis::AXIS_TYPE_ORIGINAL) {
      orig_to_first_vec_id_.emplace(axis_info.id, axis_info.id);
    }

    axis_ids.push(axis_info.id);
    while (axis_ids.size() > 0U) {
      cur_axis_id = axis_ids.front();
      axis_ids.pop();
      if (orig_axes_info_.find(cur_axis_id) != orig_axes_info_.end()) { // 已经搜索过的直接拿过来用
        orig_axes_info_[axis_info.id].insert(orig_axes_info_[axis_info.id].end(),
                                             orig_axes_info_[cur_axis_id].begin(),
                                             orig_axes_info_[cur_axis_id].end());
      } else if (axes_info_[cur_axis_id].type == ascir::Axis::AXIS_TYPE_ORIGINAL) {
        orig_axes_info_[axis_info.id].emplace_back(cur_axis_id);
      } else {
        for (uint32_t i = 0U; i < axes_info_[cur_axis_id].from.size(); i++) {
          axis_ids.push(axes_info_[cur_axis_id].from[i]);
        }
      }
    }
  }
}

void AscendGraphParser::ParserSchedInfo(const ascir::Graph &graph) {
  for (auto &ax : graph.axis()) {
    axes_info_[ax.id] = ax; // 记录ascend ir轴信息便于后续搜索
  }

  // 获取node调度信息
  for (auto &node : graph.GetAllNodes()) {
    vector<ascir::Axis> axes;  // 记录调度轴
    vector<int64_t> block_dim; // block outer的轴id
    for (auto &axis_id : node.attr.sched.axis()) {
      if (axes_info_[axis_id].type == ascir::Axis::AXIS_TYPE_BLOCK_OUTER) {
        block_dim.emplace_back(axis_id);
        continue;
      }
      axes.emplace_back(axes_info_[axis_id]);
      // 遍历到loop_axis停止
      if (axis_id == node.attr.sched.loop_axis()) {
        break;
      }
    }
    auto exe_order = node.attr.sched.exec_order();
    exc_order_node_[exe_order] = node;

    struct ScheduleAttr sched_info = {
      axes,
      block_dim,
      exe_order,
      node.attr.sched.loop_axis(),
    };
    graph_sched_info_.emplace(node, std::move(sched_info));
  }
}

Status AscendGraphParser::CreateSubAxisInfo(const ascir::Graph &graph) {
  std::vector<std::string> orig_name;
  for (auto &axis_info : graph.axis()) {
    if (sub_axes_info_.find(axis_info.id) == sub_axes_info_.end()) {
      SubAxisPtr sub_axis_ptr = MakeShared<SubAxis>();
      ATT_CHECK_NOTNULL(sub_axis_ptr, "Create sub axes failed.");
      ParserSubAxis(axis_info, graph, sub_axis_ptr);
      if (orig_axes_info_.find(axis_info.id) != orig_axes_info_.end()) {
        for (auto &axis_id : orig_axes_info_[axis_info.id]) {
          if (axes_info_.find(axis_id) != axes_info_.end()) {
            orig_name.emplace_back(axes_info_[axis_id].name);
          }
        }
      }
      sub_axis_ptr->orig_axis_name = orig_name;
      sub_axes_info_[axis_info.id] = sub_axis_ptr;
      orig_name.clear();
    }
  }

  //  BindMulticore属性传递到原始轴
  int64_t origin_axis;
  for (auto &axis_info : graph.axis()) {
    if (sub_axes_info_[axis_info.id]->is_bind_multi_core) {
      for (auto &origin_axis : orig_axes_info_[axis_info.id]) {
        sub_axes_info_[origin_axis]->is_bind_multi_core = true;
      }
    }
  }

  // 获取parent轴大小
  Expr father_size;
  for (auto &ax : graph.axis()) {
    for (size_t i = 0U; i < ax.from.size(); i++) {
      if (i == 0U) {
        father_size = sub_axes_info_[ax.from[i]]->GetRepeat();
      } else {
        father_size = Mul(father_size, sub_axes_info_[ax.from[i]]->GetRepeat());
      }
      parent_axes_info_[ax.id].push_back(ax.from[i]);
    }
    sub_axes_info_[ax.id]->parent_size = father_size;
  }
  MakeSubAxisRelation();
  return SUCCESS;
}

void AscendGraphParser::ParserSubAxis(const ascir::Axis &axis, const ascir::Graph &graph, SubAxisPtr &sub_axis_ptr) {
  auto name = axis.name;
  // 轴没有设置名字用轴id表示，轴id唯一
  if (name.empty()) {
    name += std::to_string(axis.id);
  }
  sub_axis_ptr->name = name;

  if ((axis.type == ascir::Axis::AXIS_TYPE_BLOCK_INNER) || (axis.type == ascir::Axis::AXIS_TYPE_BLOCK_OUTER)) {
    sub_axis_ptr->is_bind_multi_core = true;
  } else {
    sub_axis_ptr->is_bind_multi_core = false;
  }
  sub_axis_ptr->enable_pad = axis.allow_oversize_axis;
  sub_axis_ptr->enable_tail = axis.allow_unaligned_tail;
  sub_axis_ptr->axis_type = ConvertAxisType(axis.type);
  sub_axis_ptr->is_split = (sub_axis_ptr->axis_type == AxisPosition::OUTER);
  sub_axis_ptr->align = axis.align;

  if (!axis.size.nums.empty() && (graph.size_var[axis.size.nums[0]].type == ascir::SizeVar::SIZE_TYPE_CONST)) {
    sub_axis_ptr->value = graph.size_var[axis.size.nums[0]].value;
  } else {
    sub_axis_ptr->value = kVarValue;
  }

  for (auto &num : axis.size.nums) {
    sub_axis_ptr->repeat.nums.emplace_back(graph.size_var[num].name);
  }
  for (auto &den : axis.size.dens) {
    sub_axis_ptr->repeat.dens.emplace_back(graph.size_var[den].name);
  }
  sub_axis_ptr->repeat.value_range = axis.size.value_range;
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

SizeInfo AscendGraphParser::ConvertAscirSize(const ascir::SizeExpr &tensor_size, const ascir::Graph &graph) {
  SizeInfo size_info;
  for (auto &num : tensor_size.nums) {
    size_info.nums.emplace_back(graph.size_var[num].name);
  }
  for (auto &den : tensor_size.dens) {
    size_info.dens.emplace_back(graph.size_var[den].name);
  }
  return size_info;
}

Status AscendGraphParser::ParseTensorMemInfo(const ascir::TensorAttr &ascir_tensor_info,
                                             const TensorPtr &tensor) {
  ContainerPtr container{nullptr};
  if (ascir_tensor_info.mem.alloc_type == ascir::ALLOC_TYPE_QUEUE) {
    if (queue_containers_.find(ascir_tensor_info.que.id) == queue_containers_.end()) {
      const std::string user_set_name = ascir_tensor_info.que.name;
      std::string name = user_set_name.empty() ? "Q" + std::to_string(ascir_tensor_info.que.id) :
        user_set_name;
      auto queue_ptr = MakeShared<Queue>(name);
      ATT_CHECK_NOTNULL(queue_ptr, "Create queue failed.");
      queue_ptr->container_id = ascir_tensor_info.que.id;
      queue_ptr->buffer_num = ascir_tensor_info.que.buf_num;

      if (ascir_tensor_info.mem.hardware == ascir::MEM_HARDWARE_GM) {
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
  } else if (ascir_tensor_info.mem.alloc_type == ascir::ALLOC_TYPE_BUFFER) {
    if (buf_containers_.find(ascir_tensor_info.buf.id) == buf_containers_.end()) {
      const std::string user_set_name = ascir_tensor_info.que.name;
      std::string name = user_set_name.empty() ? "BUF" + std::to_string(ascir_tensor_info.buf.id) :
        user_set_name;
      auto buf_ptr = MakeShared<Buf>(name);
      ATT_CHECK_NOTNULL(buf_ptr, "Create buffer failed.");
      buf_ptr->container_id = ascir_tensor_info.que.id;
      if (ascir_tensor_info.mem.hardware == ascir::MEM_HARDWARE_GM) {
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
    for (const auto &axis_id : ascir_tensor_info.vectorized_axis()) {
      for (const auto &buf_scope : container->buf_location) {
        tuning_space_->related_scopes[sub_axes_info_[axis_id]].insert(buf_scope);
      }
    }
  }

  if ((container != nullptr) && (ascir_tensor_info.opt.merge_scope != ascir::ID_NONE)) {
    combined_tensors_[container][ascir_tensor_info.opt.merge_scope].emplace_back(tensor);
  }
  if (container == nullptr) {
    ATTLOGD("Tensor [%s] container not get.", tensor->name.c_str());
  } else {
    ATTLOGD("Get tensor [%s] container [%s][%d] success.", tensor->name.c_str(),
      container->name.c_str(), container->container_id);
  }
  return SUCCESS;
}

void AscendGraphParser::ComputeTensorOrigIdx(TensorPtr &tensor) {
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

void AscendGraphParser::ComputeTensorSizes(TensorPtr &tensor, ascir::TensorView &tensor_view,
                                           const ascir::Graph &graph,
                                           bool &inside_loop, int64_t &loop_axis) {
  std::unordered_map<int64_t, int64_t> rec_idx;
  int64_t last_axis = -1;

  for (auto &axis_id : tensor_view.vectorized_axis()) {
    for (size_t i = 0U; i < tensor_view.axis().size(); i++) {
      if (axis_id != tensor_view.axis()[i]) {
        continue;
      }
      // 记录向量轴信息
      if (tensor_view.strides()[i].is_zero) {
        break;
      }
      tensor->repeat.emplace_back(ConvertAscirSize(tensor_view.repeats()[i], graph));
      tensor->stride.emplace_back(ConvertAscirSize(tensor_view.strides()[i], graph));
      tensor->dim_info.emplace_back(sub_axes_info_[axis_id]);
      tensor->loop_info.emplace_back(inside_loop);
      for (size_t j = 0U; j < i; j++) {
        if ((rec_idx.find(j) != rec_idx.end()) && (orig_axes_info_[axis_id] == orig_axes_info_[rec_idx[j]])) {
          tensor->orig_idx.emplace_back(j);
          break;
        }
      }
      if (tensor->orig_idx.size() < tensor->repeat.size()) {
        tensor->orig_idx.emplace_back(i);
      }
      rec_idx[i] = axis_id;
      last_axis = axis_id;
      break;
    }
    inside_loop = inside_loop || (axis_id == loop_axis);
  }
}

Status AscendGraphParser::GetTensorSizes(TensorPtr &tensor, ascir::TensorView &tensor_view, const ascir::Graph &graph,
                                         std::unordered_set<int64_t> &valid_axis, int64_t &loop_axis) {
  // 目前tensor axis等同node的axis
  auto axis_num = tensor_view.axis().size();
  auto vectorized_axis = tensor_view.vectorized_axis();
  bool inside_loop = true; // tensor是否在loop轴里面

  if (find(vectorized_axis.begin(), vectorized_axis.end(), loop_axis) != vectorized_axis.end()) {
    inside_loop = false;
  }
  SizeInfo repeat;
  SizeInfo stride;
  // 把stride为0的排除
  for (size_t i = 0U; i < axis_num; i++) {
    if (!tensor_view.strides()[i].is_zero) {
      valid_axis.insert(tensor_view.axis()[i]);
    }
  }
  // 获取vectorized轴之外包含stride==0的repeat信息
  if (vectorized_axis.size() == 0U) {
    ATTLOGW("Get tensor [%s] vectorized axis num==0.",  tensor->name.c_str());
    ComputeTensorSizes(tensor, tensor_view, graph, inside_loop, loop_axis);
    ComputeTensorOrigIdx(tensor);
    return SUCCESS;
  }
  bool enter_block = false;
  for (size_t i = 0U; i < axis_num; i++) {
    if (find(vectorized_axis.begin(), vectorized_axis.end(), tensor_view.axis()[i]) == vectorized_axis.end()) {
      if (sub_axes_info_[tensor_view.axis()[i]]->is_bind_multi_core) {
        enter_block = true;
      }
      if (!enter_block) {
        continue;
      }
      // 非向量轴且是block inner轴
      tensor->ori_dim_info.emplace_back(sub_axes_info_[tensor_view.axis()[i]]);
      tensor->ori_repeat.emplace_back(ConvertAscirSize(tensor_view.repeats()[i], graph));
      if (tensor_view.strides()[i].is_zero) {
        SizeInfo size_info;
        size_info.is_zero = true;
        tensor->ori_stride.emplace_back(size_info);
      } else {
        tensor->ori_stride.emplace_back(ConvertAscirSize(tensor_view.strides()[i], graph));
      }
      if (tensor_view.axis()[i] == loop_axis) {
        break;
      }
    }
  }
  ComputeTensorSizes(tensor, tensor_view, graph, inside_loop, loop_axis);
  ComputeTensorOrigIdx(tensor);
  return SUCCESS;
}

Status AscendGraphParser::GetTensorAttrs(const ge::NodePtr &node, const TensorPtr &tensor, size_t id, bool input) {
  if (input) {
    if (id >= node->GetAllInDataAnchorsSize()) {
      ATTLOGE(FAILED, "Get tensor [%zu] info failed.", id);
      return PARAM_INVALID;
    }
    auto ascir_tensor_info = ascir::InputsView(node)[id].operator->();
    ATT_CHK_STATUS_RET(ParseTensorMemInfo(*ascir_tensor_info, tensor), "Parse tensor info failed.");
  } else {
    if (id >= node->GetAllOutDataAnchorsSize()) {
      ATTLOGE(FAILED, "Get tensor [%zu] info failed.", id);
      return PARAM_INVALID;
    }
    auto ascir_tensor_info = ascir::OutputsView(node)[id];
    ATT_CHK_STATUS_RET(ParseTensorMemInfo(ascir_tensor_info, tensor), "Parse tensor info failed.");
  }
  return SUCCESS;
}

void AscendGraphParser::SetAxisPriority(const ascir::Graph &graph) {
  static std::string move_gm_to_ub = "Load";
  static std::string move_ub_to_gm = "Store";
  static std::string abs = "Abs";
  static std::string sub = "Sub";
  static std::string div = "Div";
  static std::string exp = "Exp";
  static std::string max = "Max";
  static std::string sum = "Sum";
  static std::string cast = "Cast";
  static std::string broadcast = "Broadcast";

  static const std::unordered_set<std::string> node_types = {
    move_gm_to_ub,
    move_ub_to_gm,
    abs,
    sub,
    div,
    exp,
    max,
    sum,
    cast,
    broadcast,
  };
  std::vector<SubAxisPtr> dims;
  for (auto &node : tuning_space_->node_infos) {
    if (node_types.find(node.node_type) != node_types.end()) {
      dims = node.inputs[0]->dim_info.size() > node.outputs[0]->dim_info.size() ? node.inputs[0]->dim_info :
             node.outputs[0]->dim_info;
      if (dims.size() > 0U) {
        // 最后一个向量轴
        dims.back()->is_node_innerest_dim = true;
      }
    }
  }

  std::unordered_map<int64_t, int64_t> innest_axis;
  for (auto node : graph.GetAllNodes()) {
    innest_axis.clear();
    for (auto &axis_id : node.attr.sched.axis()) {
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
}

Status AscendGraphParser::ParserNodeOutputInfos(const ge::NodePtr &ge_node, const ascir::Graph &graph,
                                                int64_t &loop_axis, NodeInfo &node_info,
                                                std::unordered_set<int64_t> &valid_axis) {
  auto node = (ascir::NodeView)ge_node;
  uint32_t depth = 0U;

  for (size_t out_id = 0U; out_id < node->GetOpDesc()->GetAllOutputsDescSize(); out_id++) {
    // 取vectorized axis作为tensor dim, 认为vectorized axis的size才会占用local buffer
    auto output_tensor = ascir::OutputsView(node)[out_id];
    // 向量轴为空不需要创建tensor
    if (output_tensor.vectorized_axis().empty()) {
      ATTLOGD("Node [%s] output [%zu] output vectorized size empty.", node_info.name.c_str(), out_id);
      continue;
    }

    TensorPtr tensor = MakeShared<Tensor>();
    ATT_CHECK_NOTNULL(tensor, "Create tensor failed.");
    tensor->name = node->GetName() + kOutputNamePrefix + std::to_string(out_id);
    ATTLOGD("Get node [%s] output[%zu] output datatype [%s] name[%s]", node_info.name.c_str(), out_id,
             DtypeToStr(node->GetOpDesc()->GetOutputDesc(out_id).GetDataType()).c_str(), tensor->name.c_str());

    tensor->owner_node = node->GetName();
    tensor->data_type = DtypeToStr(node->GetOpDesc()->GetOutputDesc(out_id).GetDataType());
    tensor->data_type_size = ge::GetSizeByDataType(node->GetOpDesc()->GetOutputDesc(out_id).GetDataType());
    if (output_tensor.mem.hardware == ascir::MEM_HARDWARE_GM) {
      tensor->loc = HardwareDef::GM;
    } else if (output_tensor.mem.hardware == ascir::MEM_HARDWARE_UB) {
      tensor->loc = HardwareDef::UB;
    }

    ATT_CHK_STATUS_RET(GetTensorSizes(tensor, output_tensor, graph, valid_axis, loop_axis),
                       "Get tensor size[%s] failed.", tensor->name.c_str());

    ATT_CHK_STATUS_RET(GetTensorAttrs(node, tensor, out_id, false),
                       "Get node[%s] output [%zu] attrs failed.", node_info.name.c_str(), out_id);

    if (output_tensor.mem.alloc_type == ascir::ALLOC_TYPE_QUEUE) {
      depth = depth > output_tensor.que.depth ? depth : output_tensor.que.depth;
    }
    node_info.depth = depth;
    node_info.outputs.emplace_back(tensor);
    tensor_info_.emplace(tensor->name, tensor);
  }
  return SUCCESS;
}

void AscendGraphParser::UpdateTensorLocType(const ge::NodePtr &ge_node, size_t &in_id, TensorPtr &tensor) {
  auto node = (ascir::NodeView)ge_node;
  auto ascir_tensor_info = ascir::InputsView(node)[in_id];
  auto peer_out = node->GetInDataAnchor(in_id)->GetPeerOutAnchor();
  auto peer_ptr = node.inputs[in_id].operator->();

  if (ascir_tensor_info->mem.hardware == ascir::MEM_HARDWARE_GM) {
    tensor->loc = HardwareDef::GM;
  }
  if (peer_ptr->mem.hardware == ascir::MEM_HARDWARE_GM) {
    tensor->loc = HardwareDef::GM;
    if (peer_out != nullptr) {
      if (peer_out->GetOwnerNode()->GetType() == kNodeData) {
        tensor->loc = HardwareDef::GM;
      } else {
        tensor->loc = HardwareDef::L2;
      }
    }
  } else if (peer_ptr->mem.hardware == ascir::MEM_HARDWARE_UB) {
    tensor->loc = HardwareDef::UB;
  }
  if (node->GetType() == "Load") {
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

Status AscendGraphParser::ParserNodeInputInfos(const ge::NodePtr &ge_node, const ascir::Graph &graph,
                                               int64_t &loop_axis, NodeInfo &node_info,
                                               std::unordered_set<int64_t> &valid_axis) {
  auto node = (ascir::NodeView)ge_node;
  uint32_t depth = 0U;

  for (size_t in_id = 0U; in_id < node->GetOpDesc()->GetAllInputsSize(); in_id++) {
    auto peer_ptr = node.inputs[in_id].operator->();
    if (peer_ptr == nullptr) {
      continue;
    }
    TensorPtr tensor = MakeShared<Tensor>();
    ATT_CHECK_NOTNULL(tensor, "Create tensor failed.");
    tensor->name = node->GetName() + kInputNamePrefix + std::to_string(in_id);
    ATTLOGD("Get node [%s] input[%zu] datatype [%s] name[%s]", node_info.name.c_str(), in_id,
            DtypeToStr(node->GetOpDesc()->GetInputDesc(in_id).GetDataType()).c_str(), tensor->name.c_str());
    // 取vectorized axis作为tensor dim, 认为vectorized axis的size才会占用local buffer
    ATT_CHK_STATUS_RET(GetTensorSizes(tensor, *node.inputs[in_id].operator->(), graph, valid_axis, loop_axis),
                       "Get tensor size[%s] failed.", tensor->name.c_str());

    // 只有data类型的输入 tensor才有mem信息
    auto peer_out = node->GetInDataAnchor(in_id)->GetPeerOutAnchor();
    if (peer_out != nullptr) {
      if (peer_out->GetOwnerNode()->GetType() == kNodeData) {
        ATT_CHK_STATUS_RET(GetTensorAttrs(node, tensor, in_id, true),
                           "Get node[%s] input [%zu] attrs failed.", node_info.name.c_str(), in_id);
      }
      tensor->node_type = peer_out->GetOwnerNode()->GetType();
    }
    tensor->owner_node = node->GetName();
    tensor->data_type = DtypeToStr(node->GetOpDesc()->GetInputDesc(in_id).GetDataType());

    UpdateTensorLocType(ge_node, in_id, tensor);

    tensor->data_type_size = ge::GetSizeByDataType(node->GetOpDesc()->GetInputDesc(in_id).GetDataType());
    if (peer_ptr->mem.alloc_type == ascir::ALLOC_TYPE_QUEUE) {
      depth = depth > peer_ptr->que.depth ? depth : peer_ptr->que.depth;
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

Status AscendGraphParser::ConvertNodeInfos(const ge::NodePtr &ge_node, const ScheduleAttr &attrs,
                                           const ascir::Graph &graph) {
  auto node = (ascir::NodeView)ge_node;
  NodeInfo node_info;
  node_info.name = node->GetName();
  node_info.node_type = node->GetType();
  node_info.trans_config = "";

  std::unordered_set<int64_t> valid_axis;   // 把stride为0的排除后的轴
  int64_t loop_axis = attrs.loop_axis_id;

  ATT_CHK_STATUS_RET(ParserNodeOutputInfos(ge_node, graph, loop_axis, node_info, valid_axis),
                     "Parser node output info failed.");
  ATT_CHK_STATUS_RET(ParserNodeInputInfos(ge_node, graph, loop_axis, node_info, valid_axis),
                     "Parser node input info failed.");

  for (const auto &axis_info : attrs.sched_axis_info) {
    if (axes_info_.find(axis_info.id) != axes_info_.end()) {
      if (valid_axis.find(axis_info.id) != valid_axis.end()) {
        for (auto &num : axes_info_[axis_info.id].size.nums) {
          node_info.loops_times.nums.emplace_back(graph.size_var[num].name);
        }
        for (auto &den : axes_info_[axis_info.id].size.dens) {
          node_info.loops_times.dens.emplace_back(graph.size_var[den].name);
        }
      }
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

void AscendGraphParser::ParserBlockDimInfo(const ascir::Graph &graph) {
  auto sparse_info = graph.sparse();
  std::vector<std::vector<int64_t>> visited;
  std::vector<int64_t> block_info;
  // 非sparse场景
  if (sparse_info.size() == 0U) {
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
      SizeInfo size_info;
      for (auto &axis_id : block_info) {
        auto size = axes_info_[axis_id].size;
        for (auto &num : size.nums) {
          size_info.nums.emplace_back(graph.size_var[num].name);
        }
        for (auto &den : size.dens) {
          size_info.dens.emplace_back(graph.size_var[den].name);
        }
      }
      tuning_space_->block_dim.emplace_back(size_info);
    }
  }
}

void AscendGraphParser::ParserOptionalInfos(const ascir::Graph &graph) {
  auto optional_infos = graph.optional();
  for (auto optional_info : optional_infos) {
    Optional optional;
    optional.idx = optional_info.idx;
    optional.optional_name = optional_info.optional_name;
    optional.data_type = optional_info.data_type;
    optional.min_value = optional_info.min_value;
    optional.max_value = optional_info.max_value;
    ATTLOGI("Get optional info: name[%s], idx[%u], data_type[%s], min_value[%s], max_value[%s].",
            optional.optional_name.c_str(), optional.idx, optional.data_type.c_str(),
            optional.min_value.c_str(), optional.max_value.c_str());
    tuning_space_->optional_atts.push_back(optional);
  }
}

Status AscendGraphParser::ConvertToTuningSpace(const ascir::Graph &graph) {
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

  ParserBlockDimInfo(graph);
  AssembleTensorInfos();
  SetAxisPriority(graph);
  ParserOptionalInfos(graph);

  for (const auto &axis_info : sub_axes_info_) {
    ATTLOGI("Axis id[%lu], info [%s]", axis_info.first, axis_info.second->ToString().c_str());
  }
  return SUCCESS;
}

#ifdef OPEN_SPARSE
void AscendGraphParser::FIndOrigAxisFirstVecAxis(std::vector<int64_t> vec) {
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
          if (ConvertAxisType(axes_info_[axis_id].type) == AxisPosition::OUTER) {
            orig_to_first_vec_id_[orig_id] = axes_info_[axis_id].from[0];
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
    auto node = (ascir::NodeView)node_order.second;
    if ((node->GetType() == kNodeData) || (node->GetType() == kNodeWorkspace) ||
        (node->GetType() == kNodeTbufData)) {
      continue;
    }
    for (size_t in_id = 0U; in_id < node->GetOpDesc()->GetAllInputsSize(); in_id++) {
      auto peer_ptr = node.inputs[in_id].operator->();
      FIndOrigAxisFirstVecAxis(peer_ptr->vectorized_axis());
    }
    for (size_t out_id = 0U; out_id < node->GetOpDesc()->GetAllOutputsDescSize(); out_id++) {
      auto outputs = ascir::OutputsView(node)[out_id];
      FIndOrigAxisFirstVecAxis(outputs.vectorized_axis());
    }
    break;
  }
}

Status AscendGraphParser::ParserSparseInfos(const ascir::Graph &graph) {
  auto sparse_info = graph.sparse();
  int64_t sparse_group = sparse_info.size();

  if (sparse_group > 1) {
    ATTLOGE(FAILED, "Only support 1 group of sparse axis!");
    return FAILED;
  }
  auto sparse_val = sparse_info[0];
  if (sparse_val.type != ascir::Sparse::SPARSE_TYPE_OBLIQUE_BAND) {
    ATTLOGE(FAILED, "Only support SPARSE_TYPE_OBLIQUE_BAND!");
    return FAILED;
  }

  auto pre_axis = sparse_val.value.ob.pre;
  auto next_axis = sparse_val.value.ob.next;
  if ((axes_info_[pre_axis.id].type != ascir::Axis::AXIS_TYPE_ORIGINAL) &&
      (axes_info_[next_axis.id].type != ascir::Axis::AXIS_TYPE_ORIGINAL)) {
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

Status AscendGraphParser::GraphParser(const ascir::Graph &graph) {
  ParserSchedInfo(graph);
  ParserOriginAxis(graph);
  ATT_CHK_STATUS_RET(CreateSubAxisInfo(graph), "Create sub axis info failed.");
  ATT_CHK_STATUS_RET(ConvertToTuningSpace(graph),
                     "Construct tuning space from infos failed");

  std::ofstream tuning_space_file("tuning_space.json", std::ios::trunc);
  if (tuning_space_file.is_open()) {
    tuning_space_file << TuningSpacePrint();
    tuning_space_file.close();
  }
  return SUCCESS;
}

std::string AscendGraphParser::TuningSpacePrint(const NodeInfo &node_info) {
  std::ostringstream oss;
  Expr size = node_info.loops_times.GetSize();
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
  oss << "loc: " << static_cast<uint32_t>(tensor.loc) << ", ";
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
  oss << "axis_type: " << static_cast<uint32_t>(sub_axis.axis_type) << ", ";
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
  oss << ", parent_size: " << ((sub_axis.parent_size != nullptr) ? sub_axis.parent_size->Str() : "");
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
      oss << "{" << static_cast<int32_t>(buf_scope) << "}, ";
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
  for (const auto &dim : tuning_space_->block_dim) {
      oss << ((dim.GetSize() != nullptr) ? dim.GetSize()->Str() : "") << "\n";
  }
  oss << "}, \n\n";

  oss << "related_scopes: {\n";
  for (const auto &iter : tuning_space_->related_scopes) {
      oss << iter.first->name << ":";
      for (auto &type : iter.second) {
        oss << static_cast<uint32_t>(type) << ",";
      }
      oss << "\n";
  }
  oss << "}, \n";

  oss << "}";
  return oss.str();
}
}